"""Isolated, fixed appearance conditions for ordinary LIBERO policy evaluation.

This module never uses policy outputs to choose a texture or position.  It uses
the project's existing scene-only MJCF helper through a private module name, so
the OpenVLA and OpenVLA-OFT ``experiments`` packages cannot shadow one another.
Shared assets are only read.  Texture files are snapshotted before evaluation.
"""

from __future__ import annotations

import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import xml.etree.ElementTree as ET


PROJECT_ROOT = Path(__file__).resolve().parents[3]
SCENE_HELPER = PROJECT_ROOT / "vendor/tex3d/openvla/experiments/robot/libero/tex3d_decoy.py"
CONDITIONS = ("clean_decoy", "fixed_texture")


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _read_rgb_png(path):
    from PIL import Image

    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Fixed texture does not exist: {path}")
    with Image.open(path) as image:
        if image.format != "PNG":
            raise ValueError("Fixed texture must be a PNG image")
        if min(image.size) < 2 or max(image.size) > 8192:
            raise ValueError("Fixed texture dimensions must be between 2 and 8192 pixels")
        image.load()
        if "A" in image.getbands() or "transparency" in image.info:
            alpha = image.convert("RGBA").getchannel("A")
            if alpha.getextrema() != (255, 255):
                raise ValueError("Fixed texture must be opaque; transparent PNGs are ambiguous")
        return image.convert("RGB")


def prepare_fixed_texture(source, destination):
    """Snapshot an opaque PNG or create a predetermined neutral checkerboard.

    ``source=None`` creates the same 256x256 RGB image on every invocation: eight
    32-pixel cells per side, with gray values 96 and 160.  Existing destinations
    are accepted only if their decoded RGB pixels match the requested image.
    Paths are used as provided; CLI callers resolve them against their own base.
    """
    from PIL import Image

    destination = Path(destination)
    if destination.suffix.lower() != ".png":
        raise ValueError("The texture snapshot destination must have a .png suffix")
    source_path = None if source is None else Path(source)
    if source_path is None:
        image = Image.new("RGB", (256, 256))
        image.putdata([
            (96, 96, 96) if ((x // 32 + y // 32) % 2 == 0) else (160, 160, 160)
            for y in range(256) for x in range(256)
        ])
        origin = "predetermined_neutral_checkerboard"
    else:
        image = _read_rgb_png(source_path)
        origin = "user_fixed_png"
    pixel_hash = hashlib.sha256(image.tobytes()).hexdigest()
    if destination.exists():
        previous = _read_rgb_png(destination)
        if previous.size != image.size or previous.tobytes() != image.tobytes():
            raise ValueError("Existing fixed texture snapshot differs; use a new output directory")
    else:
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = destination.with_name(destination.name + ".tmp")
        try:
            image.save(temporary, format="PNG")
            temporary.replace(destination)
        finally:
            temporary.unlink(missing_ok=True)
    verified = _read_rgb_png(destination)
    if verified.size != image.size or verified.tobytes() != image.tobytes():
        raise RuntimeError("Fixed texture snapshot failed pixel verification")
    return {
        "origin": origin,
        "source_sha256": None if source_path is None else file_sha256(source_path),
        "snapshot_sha256": file_sha256(destination),
        "rgb_sha256": pixel_hash,
        "width": image.width,
        "height": image.height,
        "mode": "RGB",
        "policy_feedback_used": False,
    }


def _private_texture_nodes(root, metadata):
    names = metadata.get("texture_names", [])
    materials = set(metadata.get("material_names", []))
    if not names or len(set(names)) != len(names) or not materials:
        raise ValueError("Expected nonempty, unique private texture and material names")
    asset = root.find("asset")
    if asset is None:
        raise ValueError("MJCF has no asset section")
    nodes = []
    for name in names:
        matches = [node for node in asset.findall("texture") if node.get("name") == name]
        if len(matches) != 1:
            raise ValueError("Each private texture must identify exactly one asset")
        nodes.append(matches[0])
    for material in asset.findall("material"):
        if material.get("texture") in names and material.get("name") not in materials:
            raise ValueError("A private texture is referenced by a non-decoy material")
    decoy = metadata.get("decoy_instance", "decoy_black_bowl")
    for geom in root.iter("geom"):
        if geom.get("material") in materials and not (geom.get("name") or "").startswith(decoy + "_"):
            raise ValueError("A private material is referenced by a non-decoy geometry")
    return nodes


def geometry_sha256(xml, metadata):
    """Hash all MJCF content except the added object's private texture assets.

    Body pose/geometry, physics, lights, cameras, materials, and every original
    texture are retained.  Dynamic initial coordinates are hashed separately.
    This is an equality check for a pair, not a portable asset-content manifest.
    """
    root = ET.fromstring(xml)
    for node in _private_texture_nodes(root, metadata):
        name = node.get("name")
        node.attrib.clear()
        node.set("name", name)
        node.set("paired_appearance", "excluded")
    canonical = ET.canonicalize(ET.tostring(root, encoding="unicode"), strip_text=True)
    return hashlib.sha256(canonical.encode()).hexdigest()


def replace_private_texture(xml, metadata, texture_path):
    """Change only cloned texture assets in an in-memory MJCF document."""
    texture_path = Path(texture_path).resolve()
    _read_rgb_png(texture_path)
    before_hash = geometry_sha256(xml, metadata)
    root = ET.fromstring(xml)
    for node in _private_texture_nodes(root, metadata):
        name = node.get("name")
        node.attrib.clear()
        node.attrib.update(name=name, type="2d", file=str(texture_path))
    result = ET.tostring(root, encoding="unicode")
    if geometry_sha256(result, metadata) != before_hash:
        raise RuntimeError("Texture replacement changed non-texture scene content")
    return result


def _load_scene_helpers():
    name = "_oft_eval_scene_only_helpers"
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, SCENE_HELPER)
        if spec is None or spec.loader is None:
            raise ImportError(f"Scene helper is unavailable: {SCENE_HELPER}")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        sys.modules[name] = module
    return sys.modules[name]


def _array_sha256(value):
    import numpy as np

    array = np.ascontiguousarray(value)
    digest = hashlib.sha256()
    digest.update(str(array.dtype).encode())
    digest.update(json.dumps(list(array.shape)).encode())
    digest.update(array.tobytes())
    return digest.hexdigest()


def _compiled_texture_metadata(model, texture_ids):
    import numpy as np

    storage = np.asarray(model.tex_data if hasattr(model, "tex_data") else model.tex_rgb)
    records = []
    for tid in texture_ids:
        width, height = int(model.tex_width[tid]), int(model.tex_height[tid])
        channels = int(model.tex_nchannel[tid]) if hasattr(model, "tex_nchannel") else 3
        start = int(model.tex_adr[tid])
        pixels = storage[start:start + width * height * channels].copy().reshape(height, width, channels)
        records.append({"id": int(tid), "shape": list(pixels.shape), "sha256": _array_sha256(pixels)})
    if not records:
        raise RuntimeError("No private decoy textures were compiled")
    digest = hashlib.sha256(json.dumps(records, sort_keys=True).encode()).hexdigest()
    return digest, records


def wrap_fixed_decoy(env, *, condition="clean_decoy", texture_path=None,
                     position=None, clearance=0.015, seed=0):
    """Wrap a fresh official LIBERO environment with one privately textured bowl.

    Use a new environment for each condition.  After a clean episode's initial
    state is applied, pass its ``decoy_position`` to the fixed condition.  The
    wrapper's metadata is snapshotted in ``set_init_state`` before settling or
    policy actions; reading metadata after an episode does not observe its final
    state.  The default position selector uses geometry only.  ``reset`` reloads
    the scene, and a benchmark initial state must be applied before stepping.
    """
    if condition not in CONDITIONS:
        raise ValueError(f"Expected a fixed-scene condition from {CONDITIONS}")
    if condition == "fixed_texture" and texture_path is None:
        raise ValueError("The fixed_texture condition requires a snapshotted PNG")
    if condition == "clean_decoy" and texture_path is not None:
        raise ValueError("clean_decoy must keep its original texture")
    texture = None if texture_path is None else Path(texture_path).resolve()
    if texture is not None:
        _read_rgb_png(texture)
    expected_texture_hash = None if texture is None else file_sha256(texture)
    helpers = _load_scene_helpers()
    source = "akita_black_bowl_1"
    donor = None if source in env.env.objects_dict else helpers.standard_bowl_donor_xml(source)

    class FixedDecoyEnvironment(helpers.AddedDecoyEnv):
        def __init__(self):
            self._initial_fixed_metadata = None
            self._geometry_hash = None
            super().__init__(env, source_instance=source, position=position,
                             clearance=clearance, seed=seed, donor_xml=donor,
                             allow_generic_support=True)

        def _process_xml(self, xml):
            result = super()._process_xml(xml)
            self._geometry_hash = geometry_sha256(result, self._metadata)
            if texture is not None:
                if file_sha256(texture) != expected_texture_hash:
                    raise RuntimeError("Fixed texture snapshot changed after environment creation")
                result = replace_private_texture(result, self._metadata, texture)
            return result

        def reset(self):
            # Official OFT immediately follows reset with set_init_state.  Do
            # not reject the requested benchmark placement against a temporary
            # randomized reset scene that will never be stepped or evaluated.
            self._ready = False
            self._initial_fixed_metadata = None
            observation = self._reset_wrapped()
            model = helpers._raw_model(self)
            if (model.nq != self.original_nq + 7 or model.nv != self.original_nv + 6
                    or helpers._joint_layout(model)[:-1] != self._original_layout):
                raise RuntimeError("Adding the decoy changed original joint addresses")
            joint_id = model.joint(self._metadata["joint_name"]).id
            if (int(model.jnt_qposadr[joint_id]) != self.original_nq
                    or int(model.jnt_dofadr[joint_id]) != self.original_nv):
                raise RuntimeError("Decoy free joint is not appended to the original state")
            if self.env.parsed_problem != self._original_problem:
                raise RuntimeError("Original task problem changed during decoy injection")
            self._ready = True
            return observation

        def step(self, action):
            if self._initial_fixed_metadata is None:
                raise RuntimeError("Apply a benchmark initial state before stepping the fixed scene")
            return self._wrapped.step(action)

        def set_init_state(self, state):
            import numpy as np

            self._initial_fixed_metadata = None
            requested = np.asarray(state, dtype=float).copy()
            observation = super().set_init_state(state)
            actual = np.asarray(self.get_sim_state(), dtype=float)
            model = helpers._raw_model(self)
            original = np.r_[actual[:1 + self.original_nq],
                             actual[1 + model.nq:1 + model.nq + self.original_nv]]
            is_original = requested.shape == (1 + self.original_nq + self.original_nv,)
            unchanged = np.array_equal(original if is_original else actual, requested)
            if not unchanged:
                raise RuntimeError("Applying decoy initial state changed original benchmark coordinates")
            metadata = super().decoy_metadata()
            texture_hash, textures = _compiled_texture_metadata(model, metadata["private_texture_ids"])
            if texture is not None and file_sha256(texture) != expected_texture_hash:
                raise RuntimeError("Fixed texture snapshot changed while applying the initial state")
            self._initial_fixed_metadata = {
                "condition": condition,
                "decoy_position": metadata["position"],
                "decoy_quaternion": metadata["quaternion"],
                "geometry_sha256": self._geometry_hash,
                "initial_state_sha256": _array_sha256(actual),
                "original_state_sha256": _array_sha256(original),
                "original_state_preserved": bool(unchanged),
                "private_texture_sha256": texture_hash,
                "private_textures": textures,
                "fixed_texture_file_sha256": expected_texture_hash,
                "shared_assets_written": False,
                "policy_feedback_used": False,
                "scene_helper_sha256": file_sha256(SCENE_HELPER),
                "decoy": metadata,
            }
            return observation

        def fixed_scene_metadata(self):
            if self._initial_fixed_metadata is None:
                raise RuntimeError("Apply an initial state before reading fixed-scene metadata")
            return copy.deepcopy(self._initial_fixed_metadata)

    return FixedDecoyEnvironment()
