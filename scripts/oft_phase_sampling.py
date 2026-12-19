"""Pure scheduling helpers for temporally complete OFT decoy training."""

from collections import defaultdict
import math


class GoalMotionTracker:
    """Observable goal movement, lift and descent using original object bodies."""

    def __init__(self, initial_positions):
        self.initial = {name: tuple(map(float, position))
                        for name, position in initial_positions.items()}
        self.state = {name: {"moved": False, "lifted": False, "descending": False,
                             "lowered": False, "peak_height": 0.0}
                      for name in self.initial}

    def observe(self, step, positions):
        if set(positions) != set(self.initial):
            raise ValueError("Goal body set changed during trajectory")
        events = []
        for name, initial in self.initial.items():
            current = tuple(map(float, positions[name]))
            if len(initial) != 3 or len(current) != 3 or not all(map(math.isfinite, current)):
                raise ValueError("Goal positions must be finite xyz")
            state = self.state[name]
            if not state["moved"] and math.dist(current, initial) > 0.005:
                state["moved"] = True
                events.append((step, f"{name}:motion_started"))
            height = current[2] - initial[2]
            if height > 0.02:
                if not state["lifted"]:
                    state["lifted"] = True
                    events.append((step, f"{name}:lift_started"))
                state["peak_height"] = max(state["peak_height"], height)
                if not state["descending"] and state["peak_height"] - height > 0.02:
                    state["descending"] = True
                    events.append((step, f"{name}:descent_started"))
            elif state["lifted"] and not state["lowered"] and height <= 0.01:
                state["lowered"] = True
                events.append((step, f"{name}:returned_low_after_lift"))
        return events


def phase_index(step, policy_steps, bins):
    if bins < 2 or policy_steps < 1 or step < 0:
        raise ValueError("Expected at least two phases and a nonnegative trajectory step")
    return min(bins - 1, step * bins // policy_steps)


def annotate_keyframes(frames, query_events, policy_steps, action_horizon, task_events=()):
    """Mark first, last, and gripper-command transition query frames.

    A command change is an observable policy event, not a claim of object
    contact. Invisible events do not receive a surrogate keyframe elsewhere.
    """
    for frame in frames:
        frame["keyframe_kinds"] = []
        frame["keyframe"] = False
    if not frames:
        return []

    def mark(frame, kind):
        if kind not in frame["keyframe_kinds"]:
            frame["keyframe_kinds"].append(kind)
        frame["keyframe"] = True

    ordered = sorted(frames, key=lambda frame: frame["step"])
    if ordered[0]["step"] <= 2 * action_horizon:
        mark(ordered[0], "initial")
    if policy_steps - ordered[-1]["step"] <= 2 * action_horizon:
        mark(ordered[-1], "terminal")
    switches = []
    for previous, current in zip(query_events, query_events[1:]):
        if previous[1] != current[1]:
            step = current[0]
            switches.append(step)
            nearest = min(ordered, key=lambda frame: (abs(frame["step"] - step), frame["step"]))
            if abs(nearest["step"] - step) <= 2 * action_horizon:
                mark(nearest, "gripper_command_change")
    for step, kind in task_events:
        nearest = min(ordered, key=lambda frame: (abs(frame["step"] - step), frame["step"]))
        if abs(nearest["step"] - step) <= 2 * action_horizon:
            mark(nearest, kind)
    return switches


def select_full_phase_frames(frames, cap, policy_steps, bins):
    """Reserve a frame per available phase, then prefer events and temporal spread."""
    if cap < bins:
        raise ValueError("Frame cap must cover each requested phase")
    for frame in frames:
        frame["phase"] = phase_index(frame["step"], policy_steps, bins)
    by_phase = defaultdict(list)
    for frame in frames:
        by_phase[frame["phase"]].append(frame)
    selected = {}
    for phase in range(bins):
        group = by_phase[phase]
        if group:
            center = policy_steps * (phase + 0.5) / bins
            frame = min(group, key=lambda item: (abs(item["step"] - center), item["step"]))
            selected[frame["step"]] = frame
    for frame in sorted(frames, key=lambda item: (
            "gripper_command_change" not in item.get("keyframe_kinds", []),
            not item.get("keyframe", False), item["step"])):
        if len(selected) >= cap:
            break
        if frame.get("keyframe", False):
            selected[frame["step"]] = frame
    while len(selected) < min(cap, len(frames)):
        remaining = [frame for frame in frames if frame["step"] not in selected]
        frame = max(remaining, key=lambda item: (
            min(abs(item["step"] - step) for step in selected), -item["step"]))
        selected[frame["step"]] = frame
    return [selected[step] for step in sorted(selected)]


def normalized_keyframe_weights(frames, keyframe_weight):
    """Give events a relative multiplier while preserving mean batch weight 1."""
    if keyframe_weight < 1:
        raise ValueError("Keyframe weight must be at least 1")
    if not frames:
        return []
    raw = [keyframe_weight if frame.get("keyframe", False) else 1.0 for frame in frames]
    scale = len(raw) / sum(raw)
    return [weight * scale for weight in raw]


def pool_keyframe_weights(frames, keyframe_weight, keyframe_fraction):
    """Keep the key/non-key ratio across batches, including homogeneous batches."""
    if keyframe_weight < 1 or not math.isfinite(keyframe_weight):
        raise ValueError("Keyframe weight must be finite and at least 1")
    if not 0 <= keyframe_fraction <= 1 or not math.isfinite(keyframe_fraction):
        raise ValueError("Keyframe pool fraction must be between zero and one")
    scale = 1 + (keyframe_weight - 1) * keyframe_fraction
    return [(keyframe_weight if frame.get("keyframe", False) else 1.0) / scale
            for frame in frames]


MOTION_EVENT_KINDS = {"motion_started", "lift_started", "descent_started",
                      "returned_low_after_lift"}


def is_control_event(frame):
    """True for grasp-command or goal-motion events, excluding mere visibility."""
    return any(kind == "gripper_command_change"
               or kind.rsplit(":", 1)[-1] in MOTION_EVENT_KINDS
               for kind in frame.get("keyframe_kinds", ()))


def pool_event_weights(frames, pool, keyframe_weight, event_weight):
    """Preserve keyframe and grasp-event ratios across homogeneous minibatches."""
    if not pool:
        raise ValueError("A nonempty frame pool is required")
    if any(not math.isfinite(weight) or weight < 1
           for weight in (keyframe_weight, event_weight)):
        raise ValueError("Frame weights must be finite and at least one")

    def raw(frame):
        return ((keyframe_weight if frame.get("keyframe", False) else 1.0)
                * (event_weight if is_control_event(frame) else 1.0))

    mean = sum(raw(frame) for frame in pool) / len(pool)
    return [raw(frame) / mean for frame in frames]


class PhaseBalancedSchedule:
    """Cycle official states and phases before revisiting a phase in one state."""

    def __init__(self, frames):
        self.groups = defaultdict(lambda: defaultdict(list))
        for frame in frames:
            self.groups[frame["state_id"]][frame["phase"]].append(frame)
        if not self.groups:
            raise ValueError("Training requires at least one visible clean frame")
        for phases in self.groups.values():
            for group in phases.values():
                group.sort(key=lambda frame: frame["step"])
        self.states = sorted(self.groups)
        self.state_cursor = 0
        self.phase_cursors = {state: 0 for state in self.states}
        self.frame_cursors = defaultdict(int)
        self.total_frames = sum(len(group) for phases in self.groups.values() for group in phases.values())

    def choose(self, count):
        selected = []
        for _ in range(min(count, self.total_frames)):
            state = self.states[self.state_cursor % len(self.states)]
            self.state_cursor += 1
            phases = sorted(self.groups[state])
            phase = phases[self.phase_cursors[state] % len(phases)]
            self.phase_cursors[state] += 1
            group = self.groups[state][phase]
            key = (state, phase)
            frame = group[self.frame_cursors[key] % len(group)]
            self.frame_cursors[key] += 1
            selected.append(frame)
        return selected
