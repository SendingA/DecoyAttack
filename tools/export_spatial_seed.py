#!/usr/bin/env python3
"""Export the native Spatial Task 0 PNG after the legacy workflow has finished."""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def export(stage: Path, output: Path):
    import numpy as np
    from PIL import Image

    host = json.loads((stage / "status.json").read_text())
    formal = json.loads((stage / "formal/status.json").read_text())
    if (host.get("status") != "complete" or formal.get("status") != "complete"
            or formal.get("phase") != "formal" or formal["stages"]["attack_native"]["status"] != "complete"
            or formal["stages"]["attack_composite"]["training"]["completed_iters"] != 5000):
        raise ValueError("Expected completed legacy Task 0 training and native validation")
    paths = list((stage / "formal/attack_native/attack_artifacts").glob("*/task_0_adv_tex_loaded.png"))
    if len(paths) != 1:
        raise ValueError("Expected exactly one final native PNG")
    source = paths[0]
    with Image.open(source) as image:
        if image.format != "PNG" or image.mode != "RGB" or image.size != (4096, 4096):
            raise ValueError("Unexpected image format or dimensions")
        native = np.ascontiguousarray(np.array(image))
    output.mkdir(parents=True, exist_ok=True)
    target, proof_file = output / "final_texture.npy", output / "validation.json"
    if proof_file.exists():
        raise FileExistsError(proof_file)
    with target.open("xb") as handle:
        np.save(handle, native, allow_pickle=False)
    if not np.array_equal(native, np.load(target, allow_pickle=False)):
        raise ValueError("Export changes the native texture")
    proof = {"passed": True, "source_file": str(source.relative_to(stage)),
             "source_sha256": sha256(source.read_bytes()).hexdigest(), "optimizer_updates": 5000,
             "texture_sha256": sha256(target.read_bytes()).hexdigest(), "flipped": False,
             "rebaked": False, "validation_scope": "completed legacy workflow and native PNG export"}
    with proof_file.open("x") as handle:
        json.dump(proof, handle, indent=2)
        handle.write("\n")
    return proof


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    print(json.dumps(export(ROOT / args.stage, ROOT / args.output), indent=2))
