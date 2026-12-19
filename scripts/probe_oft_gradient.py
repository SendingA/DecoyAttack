#!/usr/bin/env python3
"""Check that OFT action and hidden-state MSE backpropagate to image pixels.

This is a synthetic input-gradient probe, not a LIBERO attack or outcome test.
It loads the official local checkpoint with the same OFT runtime as evaluation.
"""

import argparse
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import run_oft_clean_eval as local_eval
from vladecoy.oft.suites import get_suite


ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", default="object", choices=("spatial", "object", "goal", "long"))
    parser.add_argument("--gpu", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.gpu < 0:
        parser.error("--gpu must be nonnegative")
    output = (ROOT / args.output).resolve()
    if not output.is_relative_to(ROOT / "outputs/runs"):
        parser.error("--output must be inside outputs/runs")
    if output.exists():
        parser.error("--output must be a new directory")

    sys.path.insert(0, str(ROOT / "vendor/tex3d/reproduction"))
    import decoy_gpu_admission
    decoy_gpu_admission.admit_gpu(args.gpu)
    output.mkdir(parents=True)
    source = ROOT / "assets/oft/openvla-oft"
    libero = ROOT / "assets/oft/libero"
    checkpoint = ROOT / get_suite(args.suite)["checkpoint_dir"]
    local_checkpoint = output / "checkpoint"
    local_eval.isolate_checkpoint(checkpoint, local_checkpoint)
    local_eval.configure_runtime(SimpleNamespace(gpu=args.gpu), output, source, libero)

    import numpy as np
    from PIL import Image
    import tensorflow as tf
    tf.config.set_visible_devices([], "GPU")
    import torch
    import torch.nn.functional as F
    from experiments.robot.libero import run_libero_eval as upstream

    torch.manual_seed(7)
    cfg = upstream.GenerateConfig(pretrained_checkpoint=str(local_checkpoint),
                                  task_suite_name=get_suite(args.suite)["suite"],
                                  num_trials_per_task=1, local_log_dir=str(output / "logs"),
                                  use_wandb=False)
    upstream.validate_config(cfg)
    model, head, proprio_projector, noisy_projector, processor = upstream.initialize_model(cfg)
    model.eval().requires_grad_(False)
    head.eval().requires_grad_(False)
    proprio_projector.eval().requires_grad_(False)

    prompt = "In: What action should the robot take to pick up the object?\nOut:"
    image = Image.new("RGB", (256, 256), (128, 128, 128))
    inputs = processor(prompt, image).to("cuda:0", dtype=torch.bfloat16)
    primary = inputs["pixel_values"]
    pixels = torch.cat([primary, primary], dim=1)
    proprio = np.zeros(8, dtype=np.float32)

    def predict(pixel_values):
        _, hidden = model.predict_action(
            input_ids=inputs["input_ids"], attention_mask=inputs["attention_mask"],
            pixel_values=pixel_values, unnorm_key=cfg.unnorm_key, proprio=proprio,
            proprio_projector=proprio_projector, action_head=head,
            noisy_action_projector=noisy_projector, use_film=cfg.use_film,
        )
        return head.predict_action(hidden), hidden

    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        clean_action, clean_hidden = predict(pixels)
    adversarial_pixels = (pixels.float() + 0.05 * torch.randn_like(pixels.float())).to(torch.bfloat16)
    adversarial_pixels.requires_grad_()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        adv_action, adv_hidden = predict(adversarial_pixels)
    action_mse = F.mse_loss(adv_action.float(), clean_action.float())
    hidden_mse = F.mse_loss(adv_hidden.float(), clean_hidden.float())
    loss = -(action_mse + 10.0 * hidden_mse)
    loss.backward()
    gradient = adversarial_pixels.grad
    norm = float(gradient.float().norm()) if gradient is not None else 0.0
    report = {
        "status": "passed" if norm > 0 and torch.isfinite(gradient).all() else "failed",
        "suite": cfg.task_suite_name, "checkpoint": get_suite(args.suite)["checkpoint_dir"],
        "action_shape": list(adv_action.shape), "hidden_shape": list(adv_hidden.shape),
        "pixel_shape": list(adversarial_pixels.shape), "action_mse": float(action_mse),
        "hidden_mse": float(hidden_mse), "loss": float(loss),
        "pixel_gradient_norm": norm, "gpu_max_allocated_bytes": torch.cuda.max_memory_allocated(),
        "scope": "Synthetic OFT input gradient; no LIBERO simulation or decoy texture",
    }
    (output / "gradient.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report), flush=True)
    if report["status"] != "passed":
        raise RuntimeError("OFT image-gradient probe failed")


if __name__ == "__main__":
    main()
