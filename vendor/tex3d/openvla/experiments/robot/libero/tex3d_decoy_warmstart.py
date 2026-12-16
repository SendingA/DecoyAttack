"""Optional native-atlas seed with the existing aligned renderer and clean anchor.

Only the vertex residual is trainable. The original atlas remains the clean
rendering reference and the global budget center. A bounded local increment
around the seed restricts the reachable textures; this is not equivalent to
optimizing every atlas texel or restarting the original parameterization.
"""
import hashlib
import math

import numpy as np
import torch

from .tex3d_rendering import AlignedRenderer

PARAMETERIZATION_VERSION = "native_seed_bounded_vertex_residual_v1"


def _epsilon(value, name):
    value = float(value)
    if not math.isfinite(value) or not 0 <= value <= 1:
        raise ValueError(f"{name} must be finite and between zero and one")
    return value


def _array_digest(array):
    array = np.ascontiguousarray(array)
    digest = hashlib.sha256()
    digest.update(str(array.dtype).encode())
    digest.update(str(array.shape).encode())
    digest.update(memoryview(array).cast("B"))
    return digest.hexdigest()


def validate_seed_atlas(seed_atlas, original, epsilon):
    """Reject invalid or out-of-budget native seeds before creating a GL context.

    Quantization does not grant another 1/255 of budget: compare the actual uint8
    difference to the requested epsilon. The tiny tolerance is arithmetic only.
    """
    epsilon = _epsilon(epsilon, "epsilon")
    if (not isinstance(seed_atlas, np.ndarray) or not isinstance(original, np.ndarray)
            or seed_atlas.dtype != np.uint8 or original.dtype != np.uint8
            or seed_atlas.shape != original.shape or seed_atlas.ndim != 3
            or seed_atlas.shape[-1] != 3 or not seed_atlas.size):
        raise ValueError("Seed and original must be matching nonempty native H x W x 3 uint8 arrays")
    maximum = 0
    seed_flat, original_flat = seed_atlas.reshape(-1, 3), original.reshape(-1, 3)
    for start in range(0, len(seed_flat), 65536):
        delta = seed_flat[start:start+65536].astype(np.int16) - original_flat[start:start+65536].astype(np.int16)
        maximum = max(maximum, int(np.abs(delta).max()))
    if maximum > epsilon * 255 + 1e-8:
        raise ValueError(f"Seed exceeds the original-relative budget: {maximum}/255 > {epsilon}; refusing to clip it")
    return maximum


def compose_seeded_texture(original, seed_atlas, texture_delta, atlas_mask, epsilon):
    """Pure-torch NHWC composition, usable without nvdiffrast or a GPU.

    texture_delta is the already interpolated local vertex increment. Pixels
    outside UV coverage remain exactly the seed and receive no residual gradient.
    The seed must have passed validate_seed_atlas before this training helper.
    """
    epsilon = _epsilon(epsilon, "epsilon")
    if (original.ndim != 4 or original.shape[-1] != 3 or seed_atlas.shape != original.shape
            or texture_delta.shape != original.shape or atlas_mask.shape != original.shape[:-1] + (1,)):
        raise ValueError("Expected matching NHWC RGB tensors and an NHW1 UV mask")
    mask = atlas_mask.bool()
    lower, upper = (original - epsilon).clamp_min(0), (original + epsilon).clamp_max(1)
    projected = torch.clamp(seed_atlas + texture_delta * mask, min=lower, max=upper)
    return torch.where(mask, projected, seed_atlas)


class SeededAlignedRenderer(AlignedRenderer):
    """AlignedRenderer whose zero vertex residual reproduces a native uint8 seed.

    original remains T0, including the inherited clean_albedo rendering path.
    local_delta_epsilon limits increments around the seed; epsilon bounds the
    complete atlas relative to T0. Clamping and tanh can saturate gradients, which
    the experiment runner must measure rather than interpret as convergence.
    """
    def __init__(self, target, seed_atlas, epsilon=64 / 255, local_delta_epsilon=None, device="cuda"):
        epsilon = _epsilon(epsilon, "epsilon")
        local = epsilon if local_delta_epsilon is None else _epsilon(local_delta_epsilon, "local_delta_epsilon")
        seed_maximum = validate_seed_atlas(seed_atlas, target.original, epsilon)
        # Keep the original constructor and its buffers/geometry unchanged.
        super().__init__(target, epsilon=epsilon, device=device)
        self.local_delta_epsilon = local
        seed = np.ascontiguousarray(seed_atlas)
        self.register_buffer("seed_atlas", torch.as_tensor(seed, dtype=torch.float32, device=self.device)[None] / 255)
        if not np.array_equal(self.texture_uint8(), seed):
            raise RuntimeError("Zero residual failed exact native seed identity")
        self._seed_metadata = {
            "parameterization_version": PARAMETERIZATION_VERSION,
            "seed_sha256": _array_digest(seed), "T0_sha256": _array_digest(target.original),
            "hash_convention": "sha256(dtype_string + shape_string + contiguous_native_bytes)",
            "epsilon": self.epsilon, "local_delta_epsilon": self.local_delta_epsilon,
            "seed_max_delta_uint8": seed_maximum, "seed_max_delta": seed_maximum / 255,
            "seed_shape": tuple(seed.shape), "seed_dtype": "uint8",
            "zero_noise_native_identity": True, "trainable_parameter": "adv_noise",
            "clean_anchor": "T0", "outside_UV": "unchanged_seed", "seed_was_clipped": False,
        }

    def baked_texture(self):
        delta = torch.tanh(self.adv_noise) * self.local_delta_epsilon
        corners = delta[self.faces.long()].reshape(-1, 3)
        texture_delta, _ = self.dr.interpolate(corners[None].contiguous(), self.bake_rast, self.bake_faces)
        return compose_seeded_texture(self.original, self.seed_atlas, texture_delta,
                                      self.bake_rast[..., 3:4] > 0, self.epsilon)

    def seed_metadata(self):
        return dict(self._seed_metadata)
