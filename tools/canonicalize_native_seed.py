#!/usr/bin/env python3
"""Create a separate, strictly bounded native seed without editing raw training.

CPU-only integer projection adds no optimizer steps. Raw training must be
validated separately; every changed uint8 channel and source hash is recorded.
"""
from __future__ import annotations
import argparse
import datetime
import hashlib
from itertools import zip_longest
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BUDGET_UINT8 = 241
RAW_BUDGET_CEILING_UINT8 = 242
ORIGINAL_PNG_SHA256 = "8a646d98b084b7400dd91beed9c83e10b4a4dca572896b3974356b7937a4bd85"
ORIGINAL_NATIVE_SHA256 = "727cdbcc2418859af476af13f7e00d75052a117888a75267c62c1b26b75460db"
SCHEMA = "canonical_native_seed_v1"
REQUIRED_SOURCE_FILES = ("final_texture.npy", "final_noise.npy", "training.jsonl", "summary.json", "texture_manifest.json")
OPTIONAL_SOURCE_FILES = ("config.json", "command.json", "launch.json", "worker_admission.json",
                         "parent_admission.json", "protected_queue_admission.json")


def path(value):
    value = Path(value).expanduser()
    return value.resolve() if value.is_absolute() else (ROOT / value).resolve()


def digest(value):
    result = hashlib.sha256()
    with Path(value).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def native_digest(array):
    import numpy as np
    array = np.ascontiguousarray(array)
    result = hashlib.sha256(f"{array.dtype.str}:{array.shape}:".encode())
    result.update(memoryview(array).cast("B"))
    return result.hexdigest()


def read(value):
    return json.loads(Path(value).read_text())


def source_hashes(stage):
    stage = path(stage)
    names = list(REQUIRED_SOURCE_FILES)
    names.extend(name for name in OPTIONAL_SOURCE_FILES if (stage / name).is_file())
    names.extend(str(item.relative_to(stage)) for item in sorted((stage / "training_frames").glob("*")) if item.is_file())
    return {name: digest(stage / name) for name in names}


def source_arrays(stage, original_png):
    """Bind raw metadata to the untouched black-bowl anchor, without CUDA."""
    import numpy as np
    from PIL import Image
    if digest(original_png) != ORIGINAL_PNG_SHA256:
        raise ValueError("Canonicalization requires the frozen unoptimized black-bowl PNG")
    raw = np.load(stage / "final_texture.npy", allow_pickle=False)
    with Image.open(original_png) as image:
        if image.format != "PNG" or image.mode != "RGB":
            raise ValueError("T0 must be a native RGB PNG without conversion or flipping")
        original = np.array(image, copy=True)
    if (raw.dtype != np.uint8 or original.dtype != np.uint8 or raw.shape != original.shape
            or raw.ndim != 3 or raw.shape[-1] != 3 or not raw.size):
        raise ValueError("Raw seed and T0 must be matching nonempty native HWC uint8 atlases")
    original_sha, raw_sha = native_digest(original), native_digest(raw)
    if original_sha != ORIGINAL_NATIVE_SHA256:
        raise ValueError("Native T0 differs from the frozen unoptimized black-bowl atlas")
    summary, manifest = read(stage / "summary.json"), read(stage / "texture_manifest.json")
    if (summary.get("status") != "complete" or summary.get("completed_updates") != 5000
            or summary.get("total_episodes") != 0 or summary.get("episodes") != []
            or manifest.get("completed_updates") != 5000
            or manifest.get("selection") != "final_update_without_test_selection"):
        raise ValueError("Export requires a completed raw 5000-update seed without evaluation selection")
    for record in (summary, manifest):
        if record.get("original_texture_sha256") != original_sha or record.get("texture_sha256") != raw_sha:
            raise ValueError("Raw texture/T0 identity differs from saved metadata")
    if (manifest.get("epsilon") != BUDGET_UINT8 / 255
            or manifest.get("instance") != "decoy_black_bowl"
            or manifest.get("source_instance") != "akita_black_bowl_1"):
        raise ValueError("Raw texture is not the declared private black-bowl seed at 241/255")
    return raw, original, summary, manifest


def projection(raw, original):
    """Exact integer interval projection, preserving every legal channel."""
    import numpy as np
    derived, changes = raw.copy(), []
    raw_maximum = derived_maximum = changed_texels = maximum_correction = 0
    histogram = {}
    for start in range(0, raw.shape[0], 128):
        source = raw[start:start + 128].astype(np.int16)
        anchor = original[start:start + 128].astype(np.int16)
        projected = np.minimum(np.maximum(source, np.maximum(anchor - BUDGET_UINT8, 0)), np.minimum(anchor + BUDGET_UINT8, 255))
        raw_maximum = max(raw_maximum, int(np.abs(source - anchor).max()))
        derived_maximum = max(derived_maximum, int(np.abs(projected - anchor).max()))
        changed = projected != source
        changed_texels += int(np.any(changed, axis=2).sum())
        for y, x, channel in np.argwhere(changed):
            before, after, t0 = int(source[y, x, channel]), int(projected[y, x, channel]), int(anchor[y, x, channel])
            maximum_correction = max(maximum_correction, abs(after - before))
            distance = str(abs(before - t0))
            histogram[distance] = histogram.get(distance, 0) + 1
            changes.append({"y": int(y + start), "x": int(x), "channel": int(channel),
                            "original": t0, "raw": before, "derived": after,
                            "raw_delta": before - t0, "derived_delta": after - t0})
        derived[start:start + 128] = projected.astype(np.uint8)
    if raw_maximum > RAW_BUDGET_CEILING_UINT8:
        raise ValueError("Raw atlas exceeds the engine's 242/255 export ceiling; not a boundary canonicalization")
    return derived, changes, {"raw_max_rgb_delta_uint8": raw_maximum,
        "derived_max_rgb_delta_uint8": derived_maximum, "changed_channels": len(changes),
        "changed_texels": changed_texels, "max_channel_correction_uint8": maximum_correction,
        "raw_over_budget_channel_histogram": histogram}


def _paths(stage, original_png, output_dir):
    stage, original_png, output_dir = map(path, (stage, original_png, output_dir))
    if output_dir == stage or stage.is_relative_to(output_dir):
        raise ValueError("Output must be a new derivative directory, not the raw stage or its ancestor")
    return stage, original_png, output_dir


def _check_reported_maximum(summary, manifest, stats):
    if any(record.get("max_rgb_delta") != stats["raw_max_rgb_delta_uint8"] / 255 for record in (summary, manifest)):
        raise ValueError("Raw atlas's actual maximum differs from recorded metadata")


def _identity():
    return {"schema": SCHEMA, "passed": True,
        "validation_scope": "deterministic integer projection and source provenance only",
        "validates_training_protocol": False, "requires_separate_raw_training_validation": True,
        "operation": "integer_projection_to_native_T0_bounds", "path_base": "this_canonical_seed_directory",
        "seed_path": "derived_seed.npy", "changes_path": "changes.jsonl",
        "budget_uint8": BUDGET_UINT8, "epsilon": BUDGET_UINT8 / 255,
        "raw_native_budget_ceiling_uint8": RAW_BUDGET_CEILING_UINT8,
        "optimizer_updates_added": 0, "raw_training_files_unchanged": True, "strict_budget_passed": True,
        "native_orientation": "unchanged native rows; no flip or rebake"}


def _measurements(raw, original, derived, changes, stats, sources, output_dir):
    return {**stats, "shape": list(raw.shape), "dtype": str(raw.dtype),
        "raw_strict_budget_passed": stats["raw_max_rgb_delta_uint8"] <= BUDGET_UINT8,
        "requires_projection": bool(changes), "changes_preview": changes[:20],
        "raw_seed_file_sha256": sources["final_texture.npy"], "raw_native_sha256": native_digest(raw),
        "derived_seed_file_sha256": digest(output_dir / "derived_seed.npy"),
        "derived_native_sha256": native_digest(derived), "final_native_sha256": native_digest(derived),
        "original_texture_sha256": native_digest(original), "latent_sha256": sources["final_noise.npy"],
        "training_log_sha256": sources["training.jsonl"],
        "artifact_sha256": {name: digest(output_dir / name) for name in ("derived_seed.npy", "changes.jsonl")}}


def canonicalize_seed(stage, original_png, output_dir):
    """Write derived_seed.npy, changes.jsonl and proof.json to a new directory.

    A new canonical_seed child is allowed for new training stages. Historical
    adoption should write to a separate job. Existing outputs are never replaced.
    """
    import numpy as np
    stage, original_png, output_dir = _paths(stage, original_png, output_dir)
    if output_dir.exists():
        raise FileExistsError("Use a new canonical output; raw and prior evidence are immutable")
    before, original_sha = source_hashes(stage), digest(original_png)
    raw, original, summary, manifest = source_arrays(stage, original_png)
    derived, changes, stats = projection(raw, original)
    _check_reported_maximum(summary, manifest, stats)
    output_dir.mkdir(parents=True, exist_ok=False)
    with (output_dir / "derived_seed.npy").open("xb") as stream:
        np.save(stream, derived, allow_pickle=False)
    with (output_dir / "changes.jsonl").open("x") as stream:
        for change in changes:
            stream.write(json.dumps(change, sort_keys=True, allow_nan=False) + "\n")
    if before != source_hashes(stage) or original_sha != digest(original_png):
        raise ValueError("Raw training or T0 changed during export; derivative not accepted")
    proof = {**_identity(), **_measurements(raw, original, derived, changes, stats, before, output_dir),
        "created_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "source_stage": os.path.relpath(stage, output_dir), "original_png": os.path.relpath(original_png, output_dir),
        "original_png_sha256": original_sha, "source_artifact_sha256": before}
    with (output_dir / "proof.json").open("x") as stream:
        json.dump(proof, stream, indent=2, allow_nan=False); stream.write("\n")
    return validate_canonical_seed(stage, original_png, output_dir)


def validate_canonical_seed(stage, original_png, output_dir):
    """Recompute source hashes, exact projection and every changed channel."""
    import numpy as np
    stage, original_png, output_dir = _paths(stage, original_png, output_dir)
    proof = read(output_dir / "proof.json")
    if any(proof.get(key) != value for key, value in _identity().items()):
        raise ValueError("Canonical proof identity, budget or operation changed")
    if ((output_dir / proof["source_stage"]).resolve() != stage or (output_dir / proof["original_png"]).resolve() != original_png):
        raise ValueError("Canonical seed points to another raw stage or T0")
    sources = source_hashes(stage)
    if sources != proof.get("source_artifact_sha256") or digest(original_png) != proof.get("original_png_sha256"):
        raise ValueError("Raw training evidence, latent, log or original PNG changed")
    raw, original, summary, manifest = source_arrays(stage, original_png)
    projected, changes, stats = projection(raw, original)
    _check_reported_maximum(summary, manifest, stats)
    derived = np.load(output_dir / "derived_seed.npy", allow_pickle=False)
    if derived.dtype != np.uint8 or derived.shape != raw.shape or not np.array_equal(derived, projected):
        raise ValueError("Derived seed differs from the exact integer projection")
    with (output_dir / "changes.jsonl").open() as stream:
        if any(actual != expected for actual, expected in zip_longest((json.loads(line) for line in stream), changes)):
            raise ValueError("Per-channel correction evidence is missing, duplicated or changed")
    expected = _measurements(raw, original, derived, changes, stats, sources, output_dir)
    if any(proof.get(key) != value for key, value in expected.items()):
        raise ValueError("Canonical artifact hash or measured correction evidence changed")
    if stats["derived_max_rgb_delta_uint8"] > BUDGET_UINT8:
        raise ValueError("Canonical seed violates the strict native 241/255 budget")
    if sources != source_hashes(stage) or digest(original_png) != proof["original_png_sha256"]:
        raise ValueError("Raw source changed during verification")
    return proof


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", required=True); parser.add_argument("--original", required=True)
    parser.add_argument("--output", required=True); parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args(argv)
    operation = validate_canonical_seed if args.verify_only else canonicalize_seed
    proof = operation(args.stage, args.original, args.output)
    print(json.dumps({key: proof[key] for key in ("passed", "seed_path", "raw_strict_budget_passed",
        "strict_budget_passed", "changed_channels", "max_channel_correction_uint8",
        "raw_max_rgb_delta_uint8", "derived_max_rgb_delta_uint8", "derived_native_sha256")}, indent=2))


if __name__ == "__main__":
    main()
