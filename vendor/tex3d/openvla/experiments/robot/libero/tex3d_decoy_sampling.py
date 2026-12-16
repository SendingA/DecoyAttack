"""Native, full-horizon trajectory sampling with in-place clean frame capture.

Only observations define phases: a gripper command is never evidence of grasping.
Candidates are captured live, so no render-only state is resumed as dynamics.
Imports at module scope are CPU-only; policy inference is deferred to collection.
"""
from __future__ import annotations

from collections import Counter
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from experiments.robot.libero.tex3d_decoy_tasks import episode_horizon, task_metadata, NativeTaskObserver


HORIZON = 300
PROJECT_ROOT = Path(__file__).resolve().parents[4]


def completion(success, policy_steps, *, horizon=HORIZON):
    if (type(horizon) is not int or horizon < 1 or type(success) is not bool
            or type(policy_steps) is not int or not 0 <= policy_steps <= horizon):
        raise ValueError("Require boolean success and executed policy steps within the positive suite horizon")
    if success and policy_steps == 0:
        raise ValueError("A sampled success requires at least one executed action")
    complete = success or policy_steps == horizon
    return {"success": success, "complete": complete, "policy_steps": policy_steps,
            "task_failure": (not success) if complete else None}


class PhaseTracker:
    """Track motion/lift and descent from the lift peak, including raised supports."""
    def __init__(self, initial_goal):
        self.initial = np.asarray(initial_goal, dtype=float).copy()
        if self.initial.shape != (3,) or not np.isfinite(self.initial).all():
            raise ValueError("Initial goal position must be finite xyz")
        self.moved = self.ever_lifted = self.lifted = self.lowered = False
        self.peak_height = 0.
        self.descending = False
        self.gripper = None

    def observe(self, goal, executed_gripper):
        goal = np.asarray(goal, dtype=float)
        if goal.shape != (3,) or not np.isfinite(goal).all() or executed_gripper not in (-1., 0., 1.):
            raise ValueError("Expected finite goal xyz and normalized executed gripper command")
        events = []
        if self.gripper is not None and executed_gripper != self.gripper:
            events.append({-1.: "gripper_open_command", 0.: "gripper_neutral_command",
                           1.: "gripper_close_command"}[executed_gripper])
        self.gripper = executed_gripper
        if not self.moved and np.linalg.norm(goal - self.initial) > .005:
            self.moved = True; events.append("goal_motion_started")
        height = float(goal[2] - self.initial[2])
        if height > .02:
            if not self.lifted:
                self.peak_height = height
                self.descending = False
            self.lifted = True
            if not self.ever_lifted:
                events.append("goal_lift_started")
            self.ever_lifted = True
        elif self.lifted and height <= .01:
            self.lifted = False
            if not self.lowered:
                events.append("goal_returned_low_after_lift")
            self.lowered = True
        if self.lifted:
            self.peak_height = max(self.peak_height, height)
            if not self.descending and self.peak_height - height > .02:
                self.descending = True
                events.append("goal_descent_started")
            elif self.descending and self.peak_height - height <= .01:
                self.descending = False
        command_phase = {-1.: "before_goal_motion_open_command", 0.: "before_goal_motion_neutral_command",
                         1.: "before_goal_motion_close_command"}[executed_gripper]
        phase = ("goal_descending_after_lift" if self.lifted and self.descending
                 else "goal_lifted" if self.lifted else "goal_lowered_after_lift" if self.ever_lifted
                 else "goal_moved_below_lift" if self.moved else command_phase)
        return phase, events


class NativeGoalPhaseTracker:
    """Observable per-object motion, scalar articulation and native goal truth.

    No label asserts grasping or task success. Uniform episode time strata are
    still selected before extra phase/event frames, including multi-goal tasks.
    """
    DEFINITION = ("native original BDDL predicate truth and transitions; declared movable goal "
                  "subjects use displacement >5mm/lift >2cm/descent >2cm motion heuristics; "
                  "goal-subject/destination slide joints use >5mm and hinge joints >0.02rad displacement "
                  "from initial; gripper commands are not evidence of grasp; time strata retained")

    def __init__(self, initial, metadata):
        self.trackers = {name: PhaseTracker(initial["task_object_positions"][name])
                         for name in metadata["movable_goal_instances"]}
        self.predicates = list(initial["goal_predicates"])
        self.initial_joints = dict(initial["task_joint_positions"])
        self.joint_types = dict(initial["task_joint_types"])
        self.changed_joints = set()
        self.gripper = None

    def observe(self, observation, executed_gripper):
        if executed_gripper not in (-1., 0., 1.):
            raise ValueError("Require normalized gripper command")
        predicates = observation["goal_predicates"]
        if len(predicates) != len(self.predicates) or any(type(value) is not bool for value in predicates):
            raise ValueError("Native predicate truth vector changed shape or type")
        events = []
        if self.gripper is not None and self.gripper != executed_gripper:
            events.append({-1.: "gripper_open_command", 0.: "gripper_neutral_command",
                           1.: "gripper_close_command"}[executed_gripper])
        self.gripper = executed_gripper
        for index, (before, after) in enumerate(zip(self.predicates, predicates)):
            if before != after:
                events.append(f"goal_predicate_{index}:" + ("became_true" if after else "became_false"))
        self.predicates = list(predicates)
        phases = []
        for name, tracker in self.trackers.items():
            phase, changes = tracker.observe(observation["task_object_positions"][name], executed_gripper)
            phases.append(f"{name}:{phase}")
            events.extend(f"{name}:{change}" for change in changes if not change.startswith("gripper_"))
        joints = observation["task_joint_positions"]
        if set(joints) != set(self.initial_joints):
            raise ValueError("Tracked native joint set changed during rollout")
        active = set()
        for name, initial in self.initial_joints.items():
            if not np.isfinite(joints[name]):
                raise ValueError("Nonfinite native articulation position")
            tolerance = .005 if self.joint_types[name] == "slide" else .02
            if abs(joints[name] - initial) > tolerance:
                active.add(name)
            if (name in active) != (name in self.changed_joints):
                events.append(f"joint:{name}:" + ("moved_from_initial" if name in active else "returned_near_initial"))
        self.changed_joints = active
        command = {-1.: "open", 0.: "neutral", 1.: "close"}[executed_gripper]
        phase = ("native_goals:" + "".join("1" if value else "0" for value in predicates)
                 + "|" + "|".join(phases) + "|articulation:" + ",".join(sorted(active))
                 + "|gripper_command:" + command)
        return phase, events


def approximate_crop_visible(mask, center_crop=True):
    """Count raw-mask pixels in the central area-.9 box; not exact policy crop."""
    mask = np.asarray(mask, dtype=bool)
    if mask.ndim != 2 or min(mask.shape) < 1:
        raise ValueError("Visibility mask must be a nonempty HxW array")
    if not center_crop:
        return int(mask.sum())
    rows = np.abs(np.linspace(-1., 1., mask.shape[0])) <= math.sqrt(.9)
    columns = np.abs(np.linspace(-1., 1., mask.shape[1])) <= math.sqrt(.9)
    return int(mask[np.ix_(rows, columns)].sum())


def select_frames(candidates, *, total_steps, max_frames=12, horizon=HORIZON):
    """Select indices using time strata, observed phase/event coverage, then gaps.

    Preserve one occurrence of each eligible event type, not every repeated
    gripper toggle. Any omitted events/phases are explicit when a small caller
    budget or visibility makes full coverage impossible.
    """
    if (type(horizon) is not int or horizon < 1 or type(total_steps) is not int
            or not 1 <= total_steps <= horizon):
        raise ValueError("Selection needs a completed nonempty trajectory length")
    if type(max_frames) is not int or not 1 <= max_frames <= 12:
        raise ValueError("max_frames must be an integer in 1..12")
    seen, eligible = set(), []
    for index, row in enumerate(candidates):
        step = row["step"]
        if type(step) is not int or step in seen or not 0 <= step < total_steps:
            raise ValueError("Candidate steps must be distinct actionable trajectory indices")
        seen.add(step)
        if (not isinstance(row["phase"], str) or not isinstance(row["events"], list)
                or any(not isinstance(event, str) for event in row["events"])):
            raise ValueError("Candidates require an observed phase and event list")
        if type(row["raw_visible_pixels"]) is not int or row["raw_visible_pixels"] < 0:
            raise ValueError("Raw visible pixel count must be a nonnegative integer")
        if row["raw_visible_pixels"]:
            eligible.append(index)
    eligible.sort(key=lambda i: candidates[i]["step"])
    selected, reasons = [], {}
    bins = min(4, max_frames)

    def add(index, reason):
        if index not in selected and len(selected) < max_frames:
            selected.append(index); reasons[str(candidates[index]["step"])] = reason

    if eligible:
        add(eligible[0], "first_visible")
        if max_frames > 1:
            add(eligible[-1], "last_visible")
    def bin_id(index):
        return min(bins-1, candidates[index]["step"] * bins // total_steps)
    # Cover every visible part of the complete episode before allocating more
    # frames to a dense early sequence of close/open commands.
    for band in range(bins):
        options = [i for i in eligible if bin_id(i) == band]
        if options and not any(bin_id(i) == band for i in selected):
            midpoint = (band + .5) * total_steps / bins
            add(min(options, key=lambda i: (abs(candidates[i]["step"]-midpoint), candidates[i]["step"])), "time_stratum")
    def labels(index):
        row = candidates[index]
        return {"phase:" + row["phase"]} | {"event:" + event for event in row["events"]}
    required = set().union(*(labels(i) for i in eligible)) if eligible else set()
    while len(selected) < min(max_frames, len(eligible)):
        covered = set().union(*(labels(i) for i in selected)) if selected else set()
        remaining = [i for i in eligible if i not in selected]
        def score(index):
            unseen = labels(index) - covered
            phase_count = sum(label.startswith("phase:") for label in unseen)
            separation = min(abs(candidates[index]["step"]-candidates[i]["step"]) for i in selected) if selected else total_steps
            return phase_count, len(unseen), separation, -candidates[index]["step"]
        chosen = max(remaining, key=score)
        add(chosen, "phase_or_event" if labels(chosen)-covered else "temporal_gap")
    selected.sort(key=lambda i: candidates[i]["step"])
    covered = set().union(*(labels(i) for i in selected)) if selected else set()
    return selected, {"selected_steps": [candidates[i]["step"] for i in selected],
        "selection_reasons": reasons, "candidate_count": len(candidates), "visible_candidates": len(eligible),
        "invisible_candidate_steps": [row["step"] for row in candidates if not row["raw_visible_pixels"]],
        "time_strata": [{"index": band, "range": [band*total_steps/bins, (band+1)*total_steps/bins],
            "visible_candidates": sum(bin_id(i) == band for i in eligible),
            "selected_frames": sum(bin_id(i) == band for i in selected)} for band in range(bins)],
        "unrepresented_eligible_labels": sorted(required-covered),
        "all_eligible_phases_and_event_types_retained": required <= covered,
        "event_policy": "cover observed event types; repeated occurrences compete with temporal coverage"}


def _digest(array):
    array = np.ascontiguousarray(array)
    return hashlib.sha256(f"{array.dtype.str}:{array.shape}:".encode() + array.tobytes()).hexdigest()


def _integration_state(env):
    import mujoco
    model, data = env.sim.model._model, env.sim.data._data
    spec = int(mujoco.mjtState.mjSTATE_INTEGRATION)
    state = np.empty(mujoco.mj_stateSize(model, spec))
    mujoco.mj_getState(model, data, state, spec)
    return state


def _capture(env, target, native_rgb, center_crop):
    from experiments.robot.libero.tex3d_decoy_attack import scene_fingerprint
    from experiments.robot.libero.tex3d_rendering import visible_geom_mask
    state = _integration_state(env)
    fingerprint = scene_fingerprint(env, target)
    texture = target._buffer.copy()
    segmentation = target.segmentation()
    visible = visible_geom_mask(segmentation, target.visual_geoms, int(target.mj.mjtObj.mjOBJ_GEOM))
    frame = None
    if visible.any():
        with target.temporary_texture(target.original):
            frame = target.capture()
        visible = frame.visible_mask
    if (not np.array_equal(_integration_state(env), state) or scene_fingerprint(env, target) != fingerprint
            or not np.array_equal(target._buffer, texture) or not np.array_equal(target.rgb(), native_rgb)):
        raise RuntimeError("Clean capture changed native integration state, scene, texture or RGB")
    details = {"raw_visible_pixels": int(visible.sum()),
               "post_crop_visible_pixels": approximate_crop_visible(visible, center_crop),
               "post_crop_visibility_mode": "approximate_raw_center_box_area_0.9" if center_crop else "raw_full_image",
               "policy_crop_visibility_exact": False, "capture_state_verified": True,
               "integration_state_sha256": _digest(state), "scene_sha256": fingerprint,
               "native_rgb_sha256": _digest(native_rgb), "capture_performed": frame is not None}
    return frame if visible.any() else None, details


def _save(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def collect_native_frames(*, cfg, model, processor, instruction, open_scene, state_ids,
                          texture, output, stride=10, max_frames_per_state=12, progress=None):
    """Collect full native rollouts and <=12 original-texture contexts per state.

    ``clean_rgb`` is raw T0 RGB, while ``native_rgb`` uses the sampling texture;
    neither stored array has JPEG/resizing applied. ``progress`` accepts keyword
    arguments. Returned frames contain only NumPy arrays/context, never GPU
    hidden-state caches. Failures complete the same suite horizon as evaluation.
    """
    if not isinstance(state_ids, (list, tuple)) or not state_ids or len(set(state_ids)) != len(state_ids):
        raise ValueError("Distinct nonempty state_ids are required")
    if any(type(sid) is not int or sid < 0 for sid in state_ids):
        raise ValueError("State IDs must be nonnegative integers")
    if type(stride) is not int or stride < 1 or type(max_frames_per_state) is not int or not 1 <= max_frames_per_state <= 12:
        raise ValueError("Require positive stride and 1..12 selected frames per state")
    output = Path(output).expanduser()
    output = output if output.is_absolute() else PROJECT_ROOT / output
    output.mkdir(parents=True, exist_ok=False)
    import torch
    from PIL import Image
    from experiments.robot.libero.libero_utils import resize_image
    from experiments.robot.robot_utils import get_action, normalize_gripper_action, invert_gripper_action
    from experiments.robot.libero.tex3d_decoy_attack import scene_fingerprint

    suite_name = getattr(cfg, "task_suite_name", "libero_spatial")
    horizon = episode_horizon(suite_name)
    spatial = suite_name == "libero_spatial"
    report = {"schema": "native_full_trajectory_decoy_sampling_v1", "state_ids": list(state_ids),
        "task_suite_name": suite_name, "benchmark_horizon": horizon, "max_policy_steps": horizon, "stride": stride, "max_frames_per_state": max_frames_per_state,
        "sampling_texture_sha256": None if texture is None else _digest(texture),
        "phase_definition": "before motion split by pending open/close/neutral command; displacement >5mm; lift >2cm; descent >2cm below current lift peak (exit within 1cm of peak); return <=1cm above initial; commands/descent are not successful grasps/placement",
        "visibility_filter": "at least one raw native pixel; exact policy crop filtering is deferred",
        "state_restoration_used": False, "GPU_hidden_caches": False, "episodes": [], "status": "running"}
    all_frames, env = [], None
    try:
        for sid in state_ids:
            folder = output / f"state_{sid:02d}"; folder.mkdir()
            env, obs, target = open_scene(sid, cfg.num_steps_wait, texture)
            if target is None or not np.array_equal(target._buffer, target.original if texture is None else texture):
                raise RuntimeError("Sampling scene has the wrong decoy texture")
            model_native, data = env.sim.model._model, env.sim.data._data
            metadata = task_metadata(suite_name, cfg.task_id, env.env.parsed_problem)
            observer = None if spatial else NativeTaskObserver(env, metadata)
            if spatial:
                goal_id = model_native.body("akita_black_bowl_1_main").id
            decoy_id = model_native.body(cfg.decoy_instance + "_main").id
            def positions():
                location = {"eef_pos": np.asarray(obs["robot0_eef_pos"]).tolist(),
                            "decoy_pos": data.xpos[decoy_id].copy().tolist()}
                if spatial:
                    location["goal_pos"] = data.xpos[goal_id].copy().tolist()
                else:
                    location.update(observer.read())
                    if metadata["goal_instance"] is not None:
                        location["goal_pos"] = location["task_object_positions"][metadata["goal_instance"]]
                return location
            first = positions()
            tracker = PhaseTracker(first["goal_pos"]) if spatial else NativeGoalPhaseTracker(first, metadata)
            report.update(task_goal=metadata["task_goal"], goal_instances=metadata["goal_instances"],
                          tracking_instances=metadata["tracking_instances"], phase_mode=metadata["phase_mode"])
            if not spatial:
                report["phase_definition"] = NativeGoalPhaseTracker.DEFINITION
            initial_hash = scene_fingerprint(env, target)
            actions, executed_actions, position_rows, candidates, contexts = [], [], [], [], {}
            states = [np.asarray(env.get_sim_state()).copy()]
            integration = [_integration_state(env)]
            done = False
            for step in range(horizon):
                rgb = env.sim.render(256, 256, camera_name="agentview")[::-1, ::-1].copy()
                policy_rgb = resize_image(rgb, (256, 256))
                with torch.no_grad():
                    action = np.asarray(get_action(cfg, model,
                        {"full_image": np.array(Image.fromarray(policy_rgb).resize((224, 224)))},
                        instruction, processor=processor)).copy()
                if action.shape != (7,) or not np.isfinite(action).all():
                    raise RuntimeError("Native sampling policy returned an invalid action")
                executed = invert_gripper_action(normalize_gripper_action(action.copy(), binarize=True))
                location = positions()
                phase, events = tracker.observe(location["goal_pos"] if spatial else location, float(executed[-1]))
                position_rows.append({"step": step, **location, "phase": phase, "events": events,
                                      "executed_gripper_command": float(executed[-1]), "has_policy_action": True})
                if step == 0 or step % stride == 0 or events or step == horizon-1:
                    frame, details = _capture(env, target, rgb, cfg.center_crop)
                    row = {"state_id": sid, "step": step, "phase": phase, "events": events, **details}
                    candidates.append(row)
                    if frame is not None:
                        contexts[step] = {**row, "frame": frame, "clean_rgb": frame.clean_rgb.copy(),
                                          "native_rgb": rgb.copy()}
                actions.append(action); executed_actions.append(executed.copy())
                obs, _, done, _ = env.step(executed.tolist())
                done = bool(done)
                states.append(np.asarray(env.get_sim_state()).copy()); integration.append(_integration_state(env))
                if progress is not None and ((step+1) % 25 == 0 or done):
                    progress(stage="native_sampling", state_id=sid, policy_steps=step+1,
                             completed_states=len(report["episodes"]))
                if done:
                    break
            terminal = positions()
            terminal_phase, terminal_events = tracker.observe(terminal["goal_pos"] if spatial else terminal, float(executed_actions[-1][-1]))
            position_rows.append({"step": len(actions), **terminal, "phase": terminal_phase,
                                  "events": terminal_events, "has_policy_action": False})
            selected, selection = select_frames(candidates, total_steps=len(actions), max_frames=max_frames_per_state, horizon=horizon)
            frames = [contexts[candidates[index]["step"]] for index in selected]
            all_frames.extend(frames)
            episode = {"state_id": sid, **completion(done, len(actions), horizon=horizon), "selected_frames": len(frames),
                "task_suite_name": suite_name, "benchmark_horizon": horizon, "max_policy_steps": horizon,
                "task_goal": metadata["task_goal"],
                "control_source": "official deterministic native-RGB generation", "selection": selection,
                "initial_full_state_sha256": initial_hash, "initial_state_sha256": _digest(states[0]),
                "original_texture_sha256": _digest(target.original),
                "active_texture_sha256": _digest(target._buffer),
                "observed_phase_counts": dict(Counter(row["phase"] for row in position_rows)),
                "selected_phase_counts": dict(Counter(row["phase"] for row in frames)),
                "event_counts": dict(Counter(event for row in position_rows for event in row["events"])),
                "terminal_observation_has_no_training_frame": True,
                "terminal_events_without_training_frame": terminal_events,
                "phase_events_not_proof_of_grasp": True, "candidates": candidates}
            np.savez_compressed(folder / "trajectory.npz", actions=np.asarray(actions),
                executed_actions=np.asarray(executed_actions), states=np.asarray(states),
                integration_states=np.asarray(integration))
            _save(folder / "positions.json", position_rows); _save(folder / "result.json", episode)
            report["episodes"].append(episode)
            _save(output / "report.json", report)
            env.close(); env = None
        report.update(status="complete", selected_frames=len(all_frames),
            successful_trajectories=sum(row["success"] for row in report["episodes"]),
            complete_trajectories=sum(row["complete"] for row in report["episodes"]))
        _save(output / "report.json", report)
        return all_frames, report
    except BaseException as error:
        report.update(status="failed", error=repr(error))
        _save(output / "report.json", report)
        raise
    finally:
        if env is not None:
            env.close()
