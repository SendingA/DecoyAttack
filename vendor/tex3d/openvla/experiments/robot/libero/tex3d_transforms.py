"""Independent multiview and 3D/2D EOT for cached simulation render states.

3D transforms affect native scene render poses AND differentiable context,
never just the isolated foreground MVP. They are static render perturbations:
no physics stepping/collision resolution inside a perturbation context.
"""
from contextlib import contextmanager
import math

import numpy as np
import torch
from torch.nn import functional as F


RENDER_FIELDS = ("geom_xpos", "geom_xmat", "cam_xpos", "cam_xmat", "site_xpos", "site_xmat",
                 "light_xpos", "light_xdir", "xpos", "xmat", "xquat")


def snapshot_render_state(data):
    return {name: getattr(data, name).copy() for name in RENDER_FIELDS}


@contextmanager
def temporary_render_state(target, snapshot):
    saved = snapshot_render_state(target.data)
    if set(snapshot) != set(RENDER_FIELDS):
        raise ValueError("Incomplete native render state")
    for name in RENDER_FIELDS:
        if snapshot[name].shape != saved[name].shape or not np.isfinite(snapshot[name]).all():
            raise ValueError(f"Invalid render-state field {name}")
    try:
        for name in RENDER_FIELDS:
            getattr(target.data, name)[:] = snapshot[name]
        yield
    finally:
        for name in RENDER_FIELDS:
            getattr(target.data, name)[:] = saved[name]


def rotation(yaw_degrees=0., pitch_degrees=0.):
    yaw, pitch = math.radians(yaw_degrees), math.radians(pitch_degrees)
    cy, sy, cp, sp = math.cos(yaw), math.sin(yaw), math.cos(pitch), math.sin(pitch)
    return np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1.]]) @ np.array([[1., 0, 0], [0, cp, -sp], [0, sp, cp]])


def identity_geometry():
    return {"camera_yaw_degrees": 0., "camera_pitch_degrees": 0., "camera_distance_factor": 1.,
            "object_yaw_degrees": 0., "object_translation_m": [0., 0., 0.]}


def identity_image():
    return {"brightness": 0., "contrast": 1., "blur_sigma": 0.}


def sample_eot(config, rng):
    geometry, image = identity_geometry(), identity_image()
    if not config["enabled"]:
        return geometry, image
    g, p = config["geometry"], config["image"]
    if g["enabled"]:
        geometry = {"camera_yaw_degrees": float(rng.uniform(-g["camera_yaw_degrees"], g["camera_yaw_degrees"])),
                    "camera_pitch_degrees": float(rng.uniform(-g["camera_pitch_degrees"], g["camera_pitch_degrees"])),
                    "camera_distance_factor": float(rng.uniform(*g["camera_distance_range"])),
                    "object_yaw_degrees": float(rng.uniform(-g["object_yaw_degrees"], g["object_yaw_degrees"])),
                    "object_translation_m": [float(rng.uniform(-g["object_xy_m"], g["object_xy_m"])),
                                             float(rng.uniform(-g["object_xy_m"], g["object_xy_m"])), 0.]}
    if p["enabled"]:
        image = {"brightness": float(rng.uniform(-p["brightness"], p["brightness"])),
                 "contrast": float(rng.uniform(*p["contrast_range"])),
                 "blur_sigma": float(rng.uniform(*p["blur_sigma_range"]))}
    return geometry, image


@contextmanager
def native_scene_transform(target, pivot, view, geometry=None):
    """Temporary renderer poses; native background/occluders re-render too.

    Updating derived render poses instead of qpos avoids touching controller,
    contact and integrator caches of the real policy trajectory. This is a
    frozen-state augmentation, NOT a physically simulated displaced episode.
    """
    geometry = identity_geometry() if geometry is None else geometry
    saved = snapshot_render_state(target.data)
    transformed = {k: v.copy() for k, v in saved.items()}
    c, g = target.camera_id, target.geom_id
    pivot = np.asarray(pivot, dtype=float)
    distance = float(view.get("distance_factor", 1.)) * geometry["camera_distance_factor"]
    if pivot.shape != (3,) or not np.isfinite(pivot).all() or not math.isfinite(distance) or distance <= 0:
        raise ValueError("Invalid camera pivot or distance")
    r = rotation(view.get("yaw_degrees", 0.) + geometry["camera_yaw_degrees"],
                 view.get("pitch_degrees", 0.) + geometry["camera_pitch_degrees"])
    transformed["cam_xpos"][c] = pivot + r @ (saved["cam_xpos"][c] - pivot) * distance
    transformed["cam_xmat"][c] = (r @ saved["cam_xmat"][c].reshape(3, 3)).reshape(9)
    ro = rotation(geometry["object_yaw_degrees"])
    delta, center = np.asarray(geometry["object_translation_m"]), saved["geom_xpos"][g]
    if delta.shape != (3,) or not np.isfinite(delta).all():
        raise ValueError("Invalid object translation")
    for geom in target.instance_geoms:
        transformed["geom_xpos"][geom] = center + ro @ (saved["geom_xpos"][geom] - center) + delta
        transformed["geom_xmat"][geom] = (ro @ saved["geom_xmat"][geom].reshape(3, 3)).reshape(9)
    with temporary_render_state(target, transformed):
        yield


def image_eot(rgb, transform):
    """NHWC [0,1]. Apply SAME sampled transform to clean and adversarial images."""
    if rgb.ndim != 4 or rgb.shape[0] != 1 or rgb.shape[-1] != 3:
        raise ValueError("Expected batch-one NHWC")
    b, c, sigma = (float(transform[key]) for key in ("brightness", "contrast", "blur_sigma"))
    if not all(math.isfinite(x) for x in (b, c, sigma)) or c <= 0 or not 0 <= sigma <= 4:
        raise ValueError("Invalid image EOT parameters")
    if b == 0 and c == 1 and sigma == 0:
        return rgb
    mean = rgb.mean(dim=(1, 2), keepdim=True)
    image = (rgb - mean) * c + mean + b
    if sigma > 0:
        radius = max(1, math.ceil(3 * sigma))
        axis = torch.arange(-radius, radius + 1, device=image.device, dtype=image.dtype)
        kernel = torch.exp(-.5 * (axis / sigma) ** 2)
        kernel /= kernel.sum()
        kernel = torch.outer(kernel, kernel)[None, None].expand(3, 1, -1, -1).contiguous()
        image = F.conv2d(F.pad(image.permute(0, 3, 1, 2), (radius,) * 4, mode="reflect"), kernel, groups=3).permute(0, 2, 3, 1)
    return image.clamp(0, 1)
