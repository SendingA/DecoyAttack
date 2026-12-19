"""Seed-relative OFT atlas composition matching OpenVLA decoy adaptation."""

import numpy as np


def validate_seed(seed, original, epsilon):
    """Require a native uint8 seed within the original-relative RGB budget."""
    if (not isinstance(seed, np.ndarray) or not isinstance(original, np.ndarray)
            or seed.dtype != np.uint8 or original.dtype != np.uint8
            or seed.shape != original.shape or seed.ndim != 3 or seed.shape[-1] != 3
            or not seed.size):
        raise ValueError("Seed and original must be matching native RGB uint8 atlases")
    maximum = int(np.abs(seed.astype(np.int16) - original.astype(np.int16)).max())
    if maximum > epsilon * 255 + 1e-8:
        raise ValueError("Transferred seed exceeds the original-relative RGB budget")
    return maximum


def make_seeded_renderer(base_class, target, seed, *, epsilon, device):
    """Retain the clean atlas while composing vertex increments around a seed."""
    import torch

    validate_seed(seed, target.original, epsilon)

    class SeededRenderer(base_class):
        def __init__(self):
            super().__init__(target, epsilon=epsilon, device=device)
            self.register_buffer("seed_atlas", torch.as_tensor(
                np.ascontiguousarray(seed), dtype=torch.float32, device=self.device)[None] / 255)

        def baked_texture(self):
            delta = torch.tanh(self.adv_noise) * self.epsilon
            corners = delta[self.faces.long()].reshape(-1, 3)
            texture_delta, _ = self.dr.interpolate(
                corners[None].contiguous(), self.bake_rast, self.bake_faces)
            mask = self.bake_rast[..., 3:4] > 0
            lower = (self.original - self.epsilon).clamp_min(0)
            upper = (self.original + self.epsilon).clamp_max(1)
            projected = torch.clamp(self.seed_atlas + texture_delta * mask,
                                    min=lower, max=upper)
            return torch.where(mask, projected, self.seed_atlas)

    renderer = SeededRenderer()
    if not np.array_equal(renderer.texture_uint8(), seed):
        raise RuntimeError("Zero OFT residual did not reproduce the OpenVLA seed")
    return renderer
