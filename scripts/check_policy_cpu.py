#!/usr/bin/env python3
"""Run one real offline OpenVLA inference per suite, using CPU and OSMesa only."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import tempfile
import time
from types import SimpleNamespace

from check_simulator import BUNDLE, LIBERO, OUTPUT, REPORT, ROOT, SUITES, run_suite


def worker(name: str, sid: int) -> None:
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "" or os.environ.get("MUJOCO_GL") != "osmesa":
        raise RuntimeError("Use the isolated CPU launcher")
    os.environ.update(OMP_NUM_THREADS="10", MKL_NUM_THREADS="10", TF_NUM_INTRAOP_THREADS="2",
                      TF_NUM_INTEROP_THREADS="1", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                      TOKENIZERS_PARALLELISM="false", HF_HOME=str(Path.cwd() / "hf"))
    engine = ROOT / "vendor/tex3d/openvla"
    vendor = BUNDLE / "vendor/openvla"
    sys.path[:0] = [str(engine), str(vendor)]
    import numpy as np
    from PIL import Image
    import torch
    import transformers
    import prismatic
    from libero.libero import benchmark
    from experiments.robot import openvla_utils as vla
    from experiments.robot.libero.libero_utils import get_libero_env, get_libero_dummy_action, resize_image
    from experiments.robot.libero.tex3d_decoy_attack import array_digest, reset_rng, scene_fingerprint
    from experiments.robot.robot_utils import set_seed_everywhere

    for module, folder in ((vla, engine), (prismatic, vendor), (benchmark, LIBERO)):
        if not Path(module.__file__).resolve().is_relative_to(folder.resolve()):
            raise RuntimeError(f"Unexpected module origin: {module.__file__}")
    if torch.cuda.is_available() or vla.DEVICE.type != "cpu":
        raise RuntimeError("GPU access must be disabled")
    torch.set_num_threads(10)
    torch.set_num_interop_threads(1)
    set_seed_everywhere(7)
    suite = benchmark.get_benchmark_dict()[name]()
    task = suite.get_task(0)
    ref = json.loads(REPORT.read_bytes())["suites"][name]["tasks"]["0"]
    expected, = (r for r in ref["per_state"] if r["state_id"] == sid)
    state = suite.get_task_init_states(0)[sid]
    with reset_rng():
        env, instruction = get_libero_env(task, "openvla", resolution=256)
        try:
            env.reset()
            env.set_init_state(state)
            for _ in range(10):
                env.step(get_libero_dummy_action("openvla"))
            hashes = dict(benchmark_initial_state_sha256=array_digest(state),
                          initial_state_sha256=array_digest(env.get_sim_state().copy()),
                          initial_full_state_sha256=scene_fingerprint(env))
            rgb = env.sim.render(256, 256, camera_name="agentview")[::-1, ::-1].copy()
        finally:
            env.close()
    if instruction != ref["instruction"] or any(expected[k] != v for k, v in hashes.items()):
        raise RuntimeError(f"{name} scene or instruction differs from historical evidence")
    if rgb.shape != (256, 256, 3) or rgb.dtype != np.uint8 or rgb.max() == rgb.min():
        raise RuntimeError("Invalid camera frame")
    image = np.array(Image.fromarray(resize_image(rgb, (256, 256))).resize((224, 224)))
    checkpoint = ROOT / "assets/models" / ("openvla-7b-finetuned-" + name.replace("_", "-"))
    cfg = SimpleNamespace(pretrained_checkpoint=str(checkpoint), load_in_8bit=False, load_in_4bit=False)
    print(f"{name} frame verified, loading {checkpoint.name}", flush=True)
    t = time.monotonic()
    model = vla.get_vla(cfg).eval().requires_grad_(False)
    processor = vla.get_processor(cfg)
    if name not in model.norm_stats or model.dtype != torch.bfloat16 or model.device.type != "cpu":
        raise RuntimeError("Unexpected policy device, dtype or normalization statistics")
    # get_vla_action sends BF16 input tensors. On CPUs without native BF16,
    # upcast the vision tensor at the module boundary to match FP32 weights.
    mode = json.loads(Path("input.json").read_bytes())["precision"]
    if mode == "fp32":
        model.float()
        model.vision_backbone.register_forward_pre_hook(lambda module, args: (args[0].float(),))
    loaded = time.monotonic()
    print(f"{name} checkpoint loaded in {loaded - t:.1f}s, generating", flush=True)
    with torch.no_grad():
        action = vla.get_vla_action(model, processor, str(checkpoint), {"full_image": image},
                                    instruction, name, center_crop=True)
    elapsed = time.monotonic() - loaded
    if action.shape != (7,) or not np.isfinite(action).all():
        raise RuntimeError(f"Invalid OpenVLA action for {name}")
    record = dict(suite=name, task_id=0, state_id=sid, instruction=instruction,
                  environment=os.path.relpath(Path(sys.prefix).resolve(), ROOT),
                  checkpoint=str(checkpoint.relative_to(ROOT)), unnorm_key=name,
                  torch=torch.__version__, transformers=transformers.__version__,
                  device=str(model.device), dtype=str(model.dtype), attention="eager", center_crop=True,
                  rendered_rgb_sha256=array_digest(rgb), before_crop_sha256=array_digest(image),
                  history_matched=True, **hashes, action=action.tolist(),
                  load_seconds=round(loaded - t, 3), inference_seconds=round(elapsed, 3))
    Path("records.json").write_text(json.dumps(record, allow_nan=False))
    print(f"{name} action {action.tolist()} generated in {elapsed:.1f}s", flush=True)


def extract_reference(history: Path) -> dict:
    """Extract only the original first action, pixel hash and file provenance."""
    import numpy as np
    from PIL import Image

    suites = {}
    for name in SUITES:
        folder = Path(f"jobs/{name}_task_00_eval_00/attempt_001/episodes/state_00")
        trajectory = history / folder / "trajectory.npz"
        image = history / folder / "first_native.png"
        with np.load(trajectory, allow_pickle=False) as trace:
            action = trace["actions"][0]
        if action.shape != (7,) or not np.isfinite(action).all():
            raise ValueError(f"Invalid historical action for {name}")
        with Image.open(image) as first:
            rgb = np.ascontiguousarray(np.asarray(first.convert("RGB")))
        rgb_hash = hashlib.sha256(f"{rgb.dtype.str}:{rgb.shape}:".encode() + rgb.tobytes()).hexdigest()
        suites[name] = dict(source=str(REPORT.parent.relative_to(ROOT / "data/raw") / folder),
                            historical_action=action.tolist(), rendered_rgb_sha256=rgb_hash,
                            first_native_png_sha256=hashlib.sha256(image.read_bytes()).hexdigest(),
                            trajectory_npz_sha256=hashlib.sha256(trajectory.read_bytes()).hexdigest())
    return dict(scene="without_decoy", task_id=0, state_id=0, suites=suites)


def comparison(report: dict, reference: dict) -> dict:
    if report["scene"] != reference["scene"] or set(report["suites"]) != set(SUITES):
        raise ValueError("Unexpected scene or suite coverage")
    differences = {}
    for name in SUITES:
        row, old = report["suites"][name], reference["suites"][name]
        if any(row[k] != reference[k] for k in ("task_id", "state_id")):
            raise ValueError("Historical action reference covers Task 0, state 0 only")
        delta = [abs(x - y) for x, y in zip(row["action"], old["historical_action"], strict=True)]
        if len(delta) != 7 or not all(map(math.isfinite, delta)):
            raise ValueError(f"Invalid policy comparison for {name}")
        differences[name] = dict(rgb_equal=row["rendered_rgb_sha256"] == old["rendered_rgb_sha256"],
                                 action_equal=max(delta) == 0, max_action_abs_diff=max(delta))
    return dict(matched_frames=sum(r["rgb_equal"] for r in differences.values()),
                matched_actions=sum(r["action_equal"] for r in differences.values()), suites=differences)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prefix", type=Path, default=Path("environment/conda_envs/openvla-local"))
    parser.add_argument("--workers", type=int, choices=(1, 2), default=2)
    parser.add_argument("--precision", choices=("fp32", "bf16"), default="fp32",
                        help="FP32 on AVX2 hosts, BF16 for CPUs with native support")
    parser.add_argument("--state-id", type=int, choices=range(50), default=0)
    parser.add_argument("--worker", choices=SUITES, help=argparse.SUPPRESS)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--compare-only", action="store_true", help="Compare saved state-0 actions without inference")
    modes.add_argument("--extract-reference", type=Path, metavar="ORIGINAL_RUN",
                       help="Read original trajectory and PNG files with the exact environment")
    args = parser.parse_args()
    if args.worker:
        worker(args.worker, args.state_id)
        return
    OUTPUT.mkdir(parents=True, exist_ok=True)
    reference = OUTPUT / "policy_reference.json"
    if args.extract_reference:
        values = extract_reference(ROOT / args.extract_reference)
        if reference.exists() and json.loads(reference.read_bytes()) != values:
            raise ValueError("Different historical files, refusing to replace the saved reference")
        reference.write_text(json.dumps(values, indent=2, allow_nan=False) + "\n")
        print(f"Verified {len(SUITES)} historical records")
        return
    if args.compare_only:
        existing = json.loads((OUTPUT / "policy_cpu.json").read_bytes())
        result = comparison(existing, json.loads(reference.read_bytes()))
        print(json.dumps(result, indent=2))
        if result["matched_actions"] != len(SUITES) or result["matched_frames"] != len(SUITES):
            raise SystemExit("CPU policy differs from the historical first step")
        return
    with tempfile.TemporaryDirectory(dir=OUTPUT, prefix="policy-cpu-") as temp:
        work = Path(temp)
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            jobs = {s: pool.submit(run_suite, ROOT / args.prefix, work, s, args.state_id, __file__,
                                   {"precision": args.precision})
                    for s in SUITES}
            suites = {s: job.result() for s, job in jobs.items()}
        report = dict(status="passed", scene="without_decoy", backend="osmesa", policy_inference=True,
                      full_rollouts=False, actions=len(suites), suites=suites)
        file = work / "policy_cpu.json"
        file.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        file.replace(OUTPUT / file.name)
    print(f"Verified {len(suites)} CPU policy actions")


if __name__ == "__main__":
    main()
