"""Trajectory-local TAAO and shared-texture gradient accumulation.

Eq.6--9 are used for unit-spaced clean features. Endpoint handling, encoder,
temperature and frame selection are explicit engineering choices. Never join
different initial-state trajectories before differencing.
"""
import math

import torch


def taao_weights(features, temperature, steps=None):
    features = torch.as_tensor(features).detach().double()
    if features.ndim != 2 or len(features) == 0 or not torch.isfinite(features).all():
        raise ValueError("Expected nonempty finite trajectory T x D features")
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("TAAO temperature must be finite and positive")
    n = len(features)
    if steps is not None:
        steps = torch.as_tensor(steps, device=features.device)
        if steps.shape != (n,) or (n > 1 and not bool(((steps[1:] - steps[:-1]) == 1).all())):
            raise ValueError("Compute TAAO before subsampling; require unit-spaced steps")
    velocity = features.new_zeros(n)
    if n == 2:
        velocity[:] = torch.linalg.vector_norm(features[1] - features[0])
    elif n > 2:
        velocity[1:-1] = torch.linalg.vector_norm(features[2:] - features[:-2], dim=-1) / 2
        # No artificial boundary spikes: copy nearest valid central estimate.
        velocity[0], velocity[-1] = velocity[1], velocity[-2]
    acceleration = features.new_zeros(n)
    if n > 1:
        acceleration[1:] = (velocity[1:] - velocity[:-1]).abs()
        acceleration[0] = acceleration[1]
    def minmax(x):
        scale = x.max() - x.min()
        return (x - x.min()) / scale if float(scale) > 1e-12 else torch.zeros_like(x)
    vhat, ahat = minmax(velocity), minmax(acceleration)
    scores = torch.maximum(vhat, ahat)
    weights = torch.softmax(scores / temperature, dim=0)
    return {"velocity": velocity, "acceleration": acceleration, "velocity_normalized": vhat,
            "acceleration_normalized": ahat, "scores": scores, "weights": weights}


def selected_weights(full_weights, indices):
    weights = torch.as_tensor(full_weights).detach().double()
    indices = list(indices)
    if not indices or len(set(indices)) != len(indices) or min(indices) < 0 or max(indices) >= len(weights):
        raise ValueError("Frame indices must be nonempty, unique and in range")
    subset = weights[indices]
    if not torch.isfinite(subset).all() or (subset <= 0).any():
        raise ValueError("Expected positive finite frame weights")
    return subset / subset.sum()


def sample_coefficient(frame_weight, trajectories, views, eot_samples):
    if any(type(n) is not int or n < 1 for n in (trajectories, views, eot_samples)):
        raise ValueError("Invalid averaging denominator")
    if not math.isfinite(float(frame_weight)) or frame_weight <= 0:
        raise ValueError("Frame weight must be positive and finite")
    return float(frame_weight) / trajectories / views / eot_samples


class SharedTextureAccumulator:
    """One optimizer update AFTER all weighted time/view/EOT terms backward.

    Frees each large VLA graph immediately; no optimizer step or texture reset
    between samples. Reports actual per-term gradient contributions, not merely
    a nonzero total left over from an earlier frame.
    """
    def __init__(self, parameter, optimizer):
        self.parameter, self.optimizer = parameter, optimizer
        parameters = [p for group in optimizer.param_groups for p in group["params"]]
        if len(parameters) != 1 or parameters[0] is not parameter:
            raise ValueError("Optimizer must own exactly one shared vertex parameter")
        self.active = False

    def begin(self):
        if self.active:
            raise RuntimeError("Previous shared update is unfinished")
        self.optimizer.zero_grad(set_to_none=True)
        self.version, self.pointer = self.parameter._version, self.parameter.data_ptr()
        self.mass, self.total, self.rows = 0., 0., []
        self.active = True

    def add(self, loss, coefficient, key):
        if not self.active or self.parameter._version != self.version or self.parameter.data_ptr() != self.pointer:
            raise RuntimeError("Texture changed or accumulation not started")
        if not math.isfinite(coefficient) or coefficient <= 0 or loss.numel() != 1 or not torch.isfinite(loss).all():
            raise ValueError("Invalid weighted objective")
        before = self.parameter.grad.detach().clone() if self.parameter.grad is not None else torch.zeros_like(self.parameter)
        (loss * coefficient).backward()
        if self.parameter.grad is None or not torch.isfinite(self.parameter.grad).all():
            raise RuntimeError("Texture gradient missing or nonfinite")
        contribution = self.parameter.grad.detach() - before
        norm = float(contribution.float().norm())
        self.mass += coefficient
        value = float(loss.detach())
        self.total += coefficient * value
        row = {"key": key, "coefficient": coefficient, "loss": value,
               "weighted_gradient_norm": norm, "finite_nonzero": math.isfinite(norm) and norm > 0}
        self.rows.append(row)
        return row

    def finish(self, update=True):
        if not self.active or not self.rows or abs(self.mass - 1.) > 1e-7:
            raise RuntimeError(f"Incomplete shared expectation; mass={getattr(self, 'mass', None)}")
        if self.parameter._version != self.version or self.parameter.data_ptr() != self.pointer:
            raise RuntimeError("Texture mutated before completing expectation")
        gradient = self.parameter.grad.detach().clone()
        if not torch.isfinite(gradient).all() or float(gradient.norm()) == 0:
            raise RuntimeError("Invalid shared gradient")
        if update:
            self.optimizer.step()
        self.active = False
        return {"weighted_objective": self.total, "coefficient_sum": self.mass,
                "gradient_norm": float(gradient.norm()), "contributions": self.rows,
                "parameter_unchanged_during_accumulation": True, "optimizer_step_applied": update}, gradient


@torch.no_grad()
def policy_visual_feature(model, inputs):
    """Available frozen encoder, explicitly NOT claiming author's VQGAN weights."""
    if model.training or any(p.requires_grad for p in model.vision_backbone.parameters()):
        raise ValueError("Feature encoder must be frozen and in eval mode")
    features = model.vision_backbone(inputs["pixel_values"])
    if features.ndim != 3 or features.shape[0] != 1:
        raise ValueError("Expected batch-one spatial patch features")
    return features.float().mean(dim=1)[0].detach().cpu()
