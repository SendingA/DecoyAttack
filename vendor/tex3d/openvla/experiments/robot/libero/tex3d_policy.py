"""Full-method OpenVLA interface: exact inference forward, explicit surrogate backward.

RGB inputs are NHWC floats in [0,1], ALREADY in LIBERO policy orientation.
JPEG/uint8 use BPDA, not a claim of exact derivatives. Autoregressive prefixes
are greedy and detached; gradients flow through logits and image-conditioned KV
cache, never through argmax. These are engineering choices, not author settings.
"""
import math

import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.nn import functional as F


def forward_exact_backward_surrogate(exact, surrogate):
    """Parentheses matter: zero-valued correction preserves exact forward bits."""
    return exact.detach() + (surrogate - surrogate.detach())


def lanczos_weights(source, destination, device, dtype=torch.float32):
    """TF resize's half-pixel Lanczos3, antialias and edge renormalization."""
    scale = max(source / destination, 1.0)
    centers = (torch.arange(destination, device=device, dtype=dtype) + .5) * source / destination - .5
    distance = (centers[:, None] - torch.arange(source, device=device, dtype=dtype)[None]) / scale
    weights = torch.sinc(distance) * torch.sinc(distance / 3)
    weights = torch.where(distance.abs() < 3, weights, torch.zeros_like(weights))
    return weights / weights.sum(dim=1, keepdim=True)


def lanczos_resize(image, size=224):
    h, w = image.shape[-2:]
    wh = lanczos_weights(h, size, image.device, image.dtype)
    ww = lanczos_weights(w, size, image.device, image.dtype)
    return torch.matmul(torch.matmul(wh, image), ww.T)


def center_crop_area(image, area=.9):
    if not 0 < area <= 1:
        raise ValueError("Crop area must be in (0,1]")
    axis = torch.linspace(-math.sqrt(area), math.sqrt(area), 224, device=image.device, dtype=image.dtype)
    yy, xx = torch.meshgrid(axis, axis, indexing="ij")
    grid = torch.stack((xx, yy), dim=-1)[None].expand(len(image), -1, -1, -1)
    # TF crop_and_resize maps normalized box endpoints onto [0, H-1].
    return F.grid_sample(image, grid, mode="bilinear", align_corners=True)


class UnifiedPreprocessor:
    """Same forward for training/evaluation; official CPU path is authoritative.

    Backward: JPEG identity, Lanczos3, area-center-crop and processor-ordered
    normalization. Rounding is identity in backward. Unsupported checkpoint
    transforms fail closed rather than silently applying different preprocessing.
    """
    def __init__(self, processor, device="cuda", dtype=torch.bfloat16, center_crop=True):
        self.processor, self.device, self.dtype = processor, torch.device(device), dtype
        self.center_crop = center_crop
        p = processor.image_processor
        if (p.image_resize_strategy != "resize-naive" or p.tvf_do_letterbox
                or any(tuple(size) != (3, 224, 224) for size in p.input_sizes)
                or len(p.tvf_normalize_params) != len(p.input_sizes)):
            raise ValueError("Only checkpoint-native 224px resize-naive transforms are validated")
        self.normalization = p.tvf_normalize_params

    def exact_inputs(self, rgb, instruction):
        from experiments.robot.libero.libero_utils import resize_image
        from experiments.robot.openvla_utils import crop_and_resize, prepare_action_inputs
        import tensorflow as tf
        if isinstance(rgb, torch.Tensor):
            rgb = rgb.detach().float().cpu().numpy()
        rgb = np.asarray(rgb)
        if rgb.ndim == 4 and rgb.shape[0] == 1:
            rgb = rgb[0]
        if rgb.ndim != 3 or rgb.shape[-1] != 3 or not np.isfinite(rgb).all():
            raise ValueError("Expected finite HWC RGB or batch size one NHWC")
        if rgb.dtype != np.uint8:
            if rgb.min() < 0 or rgb.max() > 1:
                raise ValueError("Float RGB must be in [0,1]")
            rgb = np.rint(rgb * 255).astype(np.uint8)
        image = resize_image(rgb, (224, 224))
        if self.center_crop:
            image = tf.image.convert_image_dtype(tf.convert_to_tensor(image), tf.float32)
            image = crop_and_resize(image, .9, 1)
            image = tf.image.convert_image_dtype(tf.clip_by_value(image, 0, 1), tf.uint8, saturate=True).numpy()
        prompt = f"In: What action should the robot take to {instruction.lower()}?\nOut:"
        return prepare_action_inputs(self.processor(prompt, Image.fromarray(image).convert("RGB"))
                                     .to(self.device, dtype=self.dtype))

    def smooth_pixels(self, rgb):
        if rgb.ndim != 4 or rgb.shape[0] != 1 or rgb.shape[-1] != 3:
            raise ValueError("Expected batch-one NHWC in policy orientation")
        image = lanczos_resize(rgb.permute(0, 3, 1, 2).float().clamp(0, 1)).clamp(0, 1)
        if self.center_crop:
            image = center_crop_area(image).clamp(0, 1)
        branches = []
        for params in self.normalization:
            mean = image.new_tensor(params["mean"])[None, :, None, None]
            std = image.new_tensor(params["std"])[None, :, None, None]
            branches.append((image - mean) / std)
        return torch.cat(branches, dim=1)

    def __call__(self, rgb, instruction, differentiable=False):
        result = self.exact_inputs(rgb, instruction)
        if differentiable:
            if not isinstance(rgb, torch.Tensor):
                raise TypeError("Differentiable inputs must be torch tensors")
            smooth = self.smooth_pixels(rgb).to(self.dtype)
            result["pixel_values"] = forward_exact_backward_surrogate(result["pixel_values"], smooth)
        return result

    def metadata(self):
        return {"forward": "uint8_round_JPEG_TF_Lanczos3_round_TF_area_crop_uint8_checkpoint_processor",
                "crop_area": .9 if self.center_crop else 1., "orientation": "already_rotated_180_no_second_flip",
                "normalization_in_checkpoint_branch_order": self.normalization,
                "backward": "BPDA_JPEG_and_quantization_identity_Lanczos3_area_crop_normalization",
                "exact_derivative": False, "model_dtype": str(self.dtype)}


def token_decode_table(vocab_logits, action_vocab, bin_centers, device):
    """Include ALL vocabulary entries, with upstream's clipping behavior."""
    bins = torch.as_tensor(bin_centers, device=device, dtype=torch.float32)
    index = (action_vocab - torch.arange(vocab_logits, device=device) - 1).clamp(0, len(bins) - 1)
    return bins[index]


def expected_action(logits, table, temperature=1.):
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("Softmax temperature must be finite and positive")
    return (torch.softmax(logits.float() / temperature, dim=-1) * table).sum(dim=-1)


def unnormalize_action(normalized, stats):
    lo, hi = (normalized.new_tensor(stats[key]) for key in ("q01", "q99"))
    mask = torch.as_tensor(stats.get("mask", [True] * len(lo)), device=normalized.device, dtype=torch.bool)
    return torch.where(mask, .5 * (normalized + 1) * (hi - lo) + lo, normalized)


def normalize_action(action, stats):
    lo, hi = (action.new_tensor(stats[key]) for key in ("q01", "q99"))
    mask = torch.as_tensor(stats.get("mask", [True] * len(lo)), device=action.device, dtype=torch.bool)
    if bool(((hi <= lo) & mask).any()):
        raise ValueError("Invalid action normalization range")
    return torch.where(mask, 2 * (action - lo) / (hi - lo).clamp_min(1e-12) - 1, action)


def action_objective(action, reference, mode):
    """Minimization convention; L2 norm (not MSE) over seven action channels."""
    if action.shape != reference.shape or action.shape[-1] != 7:
        raise ValueError("Expected aligned seven-dimensional actions")
    distance = torch.linalg.vector_norm(action.float() - reference.float(), dim=-1).mean()
    if mode == "untargeted":
        return -distance
    if mode == "targeted":
        return distance
    raise ValueError("Specify targeted or untargeted explicitly")


class DifferentiableActionAdapter(nn.Module):
    """Seven greedy autoregressive steps with differentiable full-vocab expectation.

    Image-conditioned KV states retain gradients. Token prefix selection is a
    stop-gradient conditioning choice, not a differentiable argmax. No hidden
    state MSE, reversed bins, teacher-forced wrong prefix, or CE auxiliary loss.
    """
    def __init__(self, model, unnorm_key="libero_spatial", temperature=1.):
        super().__init__()
        if model.training or any(p.requires_grad for p in model.parameters()):
            raise ValueError("Policy must be eval() and frozen; image gradients remain enabled")
        if model.get_action_dim(unnorm_key) != 7:
            raise ValueError("Expected seven action tokens")
        self.model, self.key, self.temperature = model, unnorm_key, float(temperature)
        if not math.isfinite(self.temperature) or self.temperature <= 0:
            raise ValueError("Invalid action expectation temperature")
        self.stats = model.get_action_stats(unnorm_key)

    def forward(self, inputs):
        current = dict(inputs)
        means, tokens, invalid_mass = [], [], []
        table = None
        for step in range(7):
            output = self.model(**current, use_cache=True, return_dict=True)
            logits = output.logits[:, -1].float()
            if table is None:
                table = token_decode_table(logits.shape[-1], self.model.vocab_size,
                                           self.model.bin_centers, logits.device)
            means.append(expected_action(logits, table, self.temperature))
            token = logits.detach().argmax(dim=-1)
            tokens.append(token)
            vocab = torch.arange(len(table), device=table.device)
            # np.digitize has 256 action token codes for 255 bin centers;
            # the positive saturation endpoint is also a valid action token.
            invalid = (vocab < self.model.vocab_size - len(self.model.bin_centers) - 1) | (vocab >= self.model.vocab_size)
            invalid_mass.append(torch.softmax(logits.detach(), -1)[:, invalid].sum(-1))
            current = {"input_ids": token[:, None], "pixel_values": inputs["pixel_values"],
                       "past_key_values": output.past_key_values}
        token_ids = torch.stack(tokens, dim=-1)
        normalized = torch.stack(means, dim=-1)
        hard = table[token_ids]
        return {"expected_normalized": normalized, "expected_raw": unnormalize_action(normalized, self.stats),
                "hard_normalized": hard, "hard_raw": unnormalize_action(hard, self.stats),
                "tokens": token_ids, "invalid_token_mass": torch.stack(invalid_mass, dim=-1)}

    @torch.no_grad()
    def real_action(self, inputs):
        """Authoritative upstream generation, not the surrogate's argmax."""
        ids = self.model.generate(**inputs, max_new_tokens=7, do_sample=False)
        count = ids.shape[1] - inputs["input_ids"].shape[1]
        if count != 7:
            raise RuntimeError(f"Policy generated {count} instead of seven action tokens")
        tokens = ids[:, -7:]
        table = token_decode_table(self.model.config.text_config.vocab_size, self.model.vocab_size,
                                   self.model.bin_centers, tokens.device)
        norm = table[tokens]
        return {"tokens": tokens, "normalized": norm, "raw": unnormalize_action(norm, self.stats)}
