"""Pinned official OFT checkpoint and LIBERO evaluation configuration.

Paths are relative to the VLADecoy project root. Revisions identify the published
merged inference checkpoints; model loading must still verify local files.
Episode limits follow the pinned upstream OFT LIBERO evaluation implementation.
"""


def _suite(suffix, revision, training_step, max_steps):
    name = "libero_" + suffix
    checkpoint = "openvla-7b-oft-finetuned-libero-" + suffix
    return {
        "suite": name,
        "repository": "moojink/" + checkpoint,
        "checkpoint_dir": "assets/models/" + checkpoint,
        "action_head_filename": f"action_head--{training_step}_checkpoint.pt",
        "proprio_projector_filename": f"proprio_projector--{training_step}_checkpoint.pt",
        "max_steps": max_steps,
        "revision": revision,
        "task_count": 10,
        "action_chunk_size": 8,
        "action_dim": 7,
        "proprio_dim": 8,
    }


SUITES = {
    "libero_spatial": _suite("spatial", "6d0231af0e48c5985f1ff86908f4674b84bc049b", 150000, 220),
    "libero_object": _suite("object", "4c89574e1c538b6c102f43f0526d60a9d3650148", 150000, 280),
    "libero_goal": _suite("goal", "c2d0f9fbbd82674683b397ff923168a12f6a307b", 50000, 300),
    "libero_10": _suite("10", "95220f9a3421a7ff12d4218e73d09ade830fa9a3", 150000, 520),
}

_ALIASES = {
    "spatial": "libero_spatial", "object": "libero_object", "goal": "libero_goal",
    "long": "libero_10", "10": "libero_10", "libero_long": "libero_10",
}


def normalize_suite(value):
    """Return a canonical supported suite name, rejecting ambiguous values."""
    if not isinstance(value, str):
        raise ValueError("Suite must be a name: spatial, object, goal, or long")
    name = value.strip().lower().replace("-", "_")
    name = _ALIASES.get(name, name)
    if name not in SUITES:
        raise ValueError("Unsupported suite; choose spatial, object, goal, or long")
    return name


def get_suite(value):
    """Return a fresh configuration dict so callers cannot alter the defaults."""
    return dict(SUITES[normalize_suite(value)])
