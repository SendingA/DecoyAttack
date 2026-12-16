"""Add one physical, privately textured bowl without editing LIBERO assets.

The original BDDL, instruction, objects of interest, and success predicate stay
unchanged.  MJCF injection happens through robosuite's XML processor.  A new free
joint is appended, so benchmark states must be extended at the qpos/qvel boundary,
not padded at the end.  Only the added object's texture is an attack parameter.
"""
from __future__ import annotations

import copy
import hashlib
import random
import re
import xml.etree.ElementTree as ET

import numpy as np


def _name(value):
    if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z][A-Za-z0-9_]*", value):
        raise ValueError("Instance names must contain only letters, digits and underscores")
    return value


def clone_decoy_xml(xml, source_instance="akita_black_bowl_1", decoy_instance="decoy_black_bowl"):
    """Append a renamed free body and private materials/textures to an MJCF string.

    Mesh assets remain shared and immutable. No original XML element is changed.
    This deliberately supports one top-level free object, not articulated assets.
    """
    source_instance, decoy_instance = _name(source_instance), _name(decoy_instance)
    if source_instance == decoy_instance:
        raise ValueError("The added decoy must have a distinct instance name")
    root = ET.fromstring(xml)
    world, asset = root.find("worldbody"), root.find("asset")
    if world is None or asset is None:
        raise ValueError("MJCF requires worldbody and asset sections")
    names = {node.get("name") for node in root.iter() if node.get("name")}
    if any(name == decoy_instance or name.startswith(decoy_instance + "_") for name in names):
        raise ValueError("Decoy instance already exists; repeated injection is forbidden")
    sources = [node for node in world.findall("body")
               if (node.get("name") or "").startswith(source_instance + "_")]
    if len(sources) != 1:
        raise ValueError("Source must identify exactly one top-level object body")
    source = sources[0]
    joints = [node for node in source.iter() if node.tag in ("joint", "freejoint")]
    if len(joints) != 1 or (joints[0].tag != "freejoint" and joints[0].get("type") != "free"):
        raise ValueError("Source object must have exactly one free joint")
    if root.find("keyframe") is not None:
        raise ValueError("Keyframes need explicit state extension; unsupported in this scene")
    clone = copy.deepcopy(source)
    renamed = {}
    for node in clone.iter():
        old = node.get("name")
        if old:
            suffix = old[len(source_instance) + 1:] if old.startswith(source_instance + "_") else old
            new = decoy_instance + "_" + suffix
            if new in names or new in renamed.values():
                raise ValueError("Decoy clone would create duplicate names")
            renamed[old] = new
            node.set("name", new)
    # Named references inside the cloned body (e.g. frame/site references).
    for node in clone.iter():
        for key, value in list(node.attrib.items()):
            if key != "name" and value in renamed:
                node.set(key, renamed[value])
    materials = {node.get("name"): node for node in asset.findall("material")}
    textures = {node.get("name"): node for node in asset.findall("texture")}
    material_map, texture_map = {}, {}
    for material_name in sorted({node.get("material") for node in clone.iter() if node.get("material")}):
        if material_name not in materials:
            raise ValueError("Source material is not an explicit asset")
        material = copy.deepcopy(materials[material_name])
        new_material = decoy_instance + "_material_" + str(len(material_map))
        if new_material in names:
            raise ValueError("Private material name already exists")
        material.set("name", new_material)
        texture_name = material.get("texture")
        if not texture_name or texture_name not in textures:
            raise ValueError("Source must have an explicit texture-backed material")
        if texture_name not in texture_map:
            texture = copy.deepcopy(textures[texture_name])
            new_texture = decoy_instance + "_texture_" + str(len(texture_map))
            if new_texture in names:
                raise ValueError("Private texture name already exists")
            texture.set("name", new_texture)
            asset.append(texture)
            texture_map[texture_name] = new_texture
        material.set("texture", texture_map[texture_name])
        asset.append(material)
        material_map[material_name] = new_material
    if not material_map:
        raise ValueError("Source has no textured visual material")
    for node in clone.iter():
        if node.get("material") in material_map:
            node.set("material", material_map[node.get("material")])
    world.append(clone)
    joint = next(node for node in clone.iter() if node.tag in ("joint", "freejoint"))
    return ET.tostring(root, encoding="unicode"), {
        "source_instance": source_instance, "decoy_instance": decoy_instance,
        "source_body_name": source.get("name"), "body_name": clone.get("name"),
        "joint_name": joint.get("name"), "material_names": list(material_map.values()),
        "texture_names": list(texture_map.values()), "source_assets_written": False,
        "mesh_assets_shared_read_only": True,
        "source_body_sha256": hashlib.sha256(ET.tostring(source)).hexdigest(),
    }


def extend_initial_state(state, original_nq, original_nv, position, quaternion=(1., 0., 0., 0.)):
    """Preserve every original time/qpos/qvel value and append a resting free body."""
    state = np.asarray(state, dtype=float)
    position, quaternion = np.asarray(position, dtype=float), np.asarray(quaternion, dtype=float)
    if state.shape != (1 + original_nq + original_nv,) or not np.isfinite(state).all():
        raise ValueError("Expected original LIBERO time/qpos/qvel state vector")
    if position.shape != (3,) or quaternion.shape != (4,) or not np.isfinite(np.r_[position, quaternion]).all():
        raise ValueError("Decoy pose requires finite xyz and wxyz quaternion")
    if not np.isclose(np.linalg.norm(quaternion), 1., atol=1e-6):
        raise ValueError("Decoy quaternion must be normalized")
    return np.concatenate((state[:1 + original_nq], position, quaternion,
                           state[1 + original_nq:], np.zeros(6)))


def _raw_model(env):
    return getattr(env.sim.model, "_model", env.sim.model)


def _raw_data(env):
    return getattr(env.sim.data, "_data", env.sim.data)


def _joint_layout(model):
    return [(model.joint(i).name, int(model.jnt_qposadr[i]), int(model.jnt_dofadr[i]), int(model.jnt_type[i]))
            for i in range(model.njnt)]


def _geom_bounds(model, data, geom_ids):
    """World AABB from compiled geometry; conservative bounds for collision tests."""
    lows, highs = [], []
    for gid in geom_ids:
        rotation = data.geom_xmat[gid].reshape(3, 3)
        center = data.geom_xpos[gid]
        kind = int(model.geom_type[gid])
        if kind == 7:  # mjGEOM_MESH
            mid = int(model.geom_dataid[gid]); start = int(model.mesh_vertadr[mid])
            vertices = model.mesh_vert[start:start + int(model.mesh_vertnum[mid])]
            points = vertices @ rotation.T + center
            low, high = points.min(0), points.max(0)
        else:
            size = model.geom_size[gid]
            if kind == 6:  # box
                half = np.abs(rotation) @ size
            elif kind == 2:  # sphere
                half = np.full(3, size[0])
            elif kind in (3, 5):  # capsule/cylinder; conservative local box
                half = np.abs(rotation) @ np.array([size[0], size[0], size[1] + (size[0] if kind == 3 else 0.)])
            elif kind == 4:  # ellipsoid
                half = np.abs(rotation) @ size
            else:
                continue  # infinite floor/plane is not a placement obstacle
            low, high = center - half, center + half
        lows.append(low); highs.append(high)
    if not lows:
        raise ValueError("Object has no bounded compiled geometry")
    return np.min(lows, axis=0), np.max(highs, axis=0)


def choose_position(local_bounds, obstacles, table_bounds, *, requested=None, clearance=.015):
    """Choose a supported tabletop position with a conservative object clearance.

    Bounds are (low, high) triples. Obstacles exclude the support table itself.
    Explicit positions are checked, never silently relocated. No simulator steps
    or state changes are used to find a placement.
    """
    low, high = (np.asarray(value, dtype=float) for value in local_bounds)
    table_low, table_high = (np.asarray(value, dtype=float) for value in table_bounds)
    if not np.isfinite(clearance) or clearance < 0:
        raise ValueError("Placement clearance must be finite and nonnegative")
    z = table_high[2] - low[2] + .001  # one millimetre above the support plane
    candidates = [requested] if requested is not None else [
        (x, y, z) for x, y in ((.18, .10), (.18, -.06), (.22, .22), (.10, -.14),
                               (-.05, -.09), (.28, .03), (.25, -.15), (-.18, -.05),
                               (.20, .36), (-.30, .05), (.34, .18), (-.30, .30))]
    for candidate in candidates:
        position = np.asarray(candidate, dtype=float)
        if position.shape != (3,) or not np.isfinite(position).all():
            raise ValueError("Decoy position must be a finite xyz world coordinate")
        first, last = low + position, high + position
        supported = (np.all(first[:2] >= table_low[:2] + clearance)
                     and np.all(last[:2] <= table_high[:2] - clearance)
                     and -.0001 <= first[2] - table_high[2] <= .01)
        overlaps = any(np.all(last + clearance > a) and np.all(first - clearance < b)
                       for a, b in obstacles)
        if supported and not overlaps:
            return position.copy()
    raise ValueError("No nonoverlapping tabletop decoy placement; configure another position")


class AddedDecoyEnv:
    """LIBERO-compatible wrapper preserving original benchmark state coordinates."""
    def __init__(self, env, *, source_instance="akita_black_bowl_1", decoy_instance="decoy_black_bowl",
                 position=None, clearance=.015, seed=0):
        self._wrapped = env
        self.source_instance, self.decoy_instance = _name(source_instance), _name(decoy_instance)
        self.requested_position = None if position is None else np.asarray(position, dtype=float).copy()
        self.clearance, self.reset_seed = float(clearance), int(seed)
        if not np.isfinite(self.clearance) or self.clearance < 0:
            raise ValueError("Placement clearance must be finite and nonnegative")
        model = _raw_model(env)
        if model.na:
            raise ValueError("Only the LIBERO time/qpos/qvel state format is supported")
        self.original_nq, self.original_nv = int(model.nq), int(model.nv)
        self._original_layout = _joint_layout(model)
        self._original_problem = copy.deepcopy(env.env.parsed_problem)
        if source_instance not in env.env.objects_dict or decoy_instance in env.env.objects_dict:
            raise ValueError("Source must be an existing object and decoy must be new")
        if not env.env.hard_reset or getattr(env.env, "_xml_processor", None) is not None:
            raise ValueError("Added decoy requires hard reset and an unused XML processor")
        # LIBERO appends Open/Close samplers on each model reload without
        # clearing this list. Preserve the constructor's baseline so every
        # explicit reset consumes the same RNG draws as the original first
        # reset, including any samplers already created by construction.
        self._initial_property_initializers = list(env.env.object_property_initializers)
        self._metadata = None
        self._ready = False
        env.env.set_xml_processor(self._process_xml)

    def __getattr__(self, name):
        return getattr(self._wrapped, name)

    def _process_xml(self, xml):
        result, self._metadata = clone_decoy_xml(xml, self.source_instance, self.decoy_instance)
        return result

    def _reset_wrapped(self):
        # Fix fixture placements too: they are absent from benchmark qpos/qvel.
        numpy_state, python_state = np.random.get_state(), random.getstate()
        try:
            self.env.object_property_initializers = list(self._initial_property_initializers)
            self._wrapped.seed(self.reset_seed)
            np.random.seed(self.reset_seed); random.seed(self.reset_seed)
            return self._wrapped.reset()
        finally:
            np.random.set_state(numpy_state); random.setstate(python_state)

    def reset(self):
        self._reset_wrapped()
        model = _raw_model(self)
        if (model.nq != self.original_nq + 7 or model.nv != self.original_nv + 6
                or _joint_layout(model)[:-1] != self._original_layout):
            raise RuntimeError("Adding the decoy changed original joint addresses")
        joint_id = model.joint(self._metadata["joint_name"]).id
        if int(model.jnt_qposadr[joint_id]) != self.original_nq or int(model.jnt_dofadr[joint_id]) != self.original_nv:
            raise RuntimeError("Decoy free joint is not appended to the original state")
        if self.env.parsed_problem != self._original_problem:
            raise RuntimeError("Original task problem changed during decoy injection")
        self._ready = True
        current = np.asarray(self.get_sim_state())
        original = np.r_[current[:1 + self.original_nq],
                         current[1 + model.nq:1 + model.nq + self.original_nv]]
        return self.set_init_state(original)

    def _place(self, original):
        model, data = _raw_model(self), _raw_data(self)
        quaternion = model.qpos0[self.original_nq + 3:self.original_nq + 7].copy()
        temporary = extend_initial_state(original, self.original_nq, self.original_nv, [0., 0., 0.], quaternion)
        self._wrapped.set_state(temporary); self.sim.forward()
        d_geoms = [i for i in range(model.ngeom)
                   if (model.geom(i).name or "").startswith(self.decoy_instance + "_")]
        local_bounds = _geom_bounds(model, data, d_geoms)
        table = [i for i in range(model.ngeom) if (model.geom(i).name or "") == "table_collision"]
        if len(table) != 1:
            raise ValueError("Expected one table_collision support geom")
        table_bounds = _geom_bounds(model, data, table)
        objects = list(self.env.objects_dict.values()) + list(self.env.fixtures_dict.values())
        obstacles = []
        for obj in objects:
            prefix = obj.name + "_"
            gids = [i for i in range(model.ngeom) if (model.geom(i).name or "").startswith(prefix)]
            if gids:
                obstacles.append(_geom_bounds(model, data, gids))
        # Robot links may hang over the table; they also cannot overlap the new bowl.
        robot_geoms = [i for i in range(model.ngeom) if (model.geom(i).name or "").startswith(("robot", "gripper"))]
        obstacles.extend(_geom_bounds(model, data, [gid]) for gid in robot_geoms)
        position = choose_position(local_bounds, obstacles, table_bounds,
                                   requested=self.requested_position, clearance=self.clearance)
        result = extend_initial_state(original, self.original_nq, self.original_nv, position, quaternion)
        material_ids = sorted({int(model.geom_matid[i]) for i in d_geoms if model.geom_matid[i] >= 0})
        texture_ids = sorted({int(tid) for mid in material_ids for tid in np.atleast_1d(model.mat_texid[mid]) if tid >= 0})
        shared = [model.geom(i).name for i in range(model.ngeom) if i not in d_geoms and model.geom_matid[i] >= 0
                  and set(map(int, np.atleast_1d(model.mat_texid[model.geom_matid[i]]))) & set(texture_ids)]
        if not texture_ids or shared:
            raise RuntimeError("Added decoy does not have isolated private texture storage")
        self._metadata.update(original_nq=self.original_nq, original_nv=self.original_nv,
            augmented_nq=int(model.nq), augmented_nv=int(model.nv),
            original_state_size=1 + self.original_nq + self.original_nv,
            augmented_state_size=1 + int(model.nq) + int(model.nv),
            original_joint_addresses_unchanged=True, original_goal_unchanged=True,
            position=position.tolist(), quaternion=quaternion.tolist(), placement_clearance=self.clearance,
            placement_method="explicit" if self.requested_position is not None else "deterministic_free_tabletop_candidate",
            private_material_ids=material_ids, private_texture_ids=texture_ids,
            shared_texture_users_outside_decoy=shared, decoy_free_joint=True,
            table_support_top=float(table_bounds[1][2]), reset_seed=self.reset_seed)
        return result

    def set_init_state(self, state):
        if not self._ready:
            raise RuntimeError("Reset the augmented environment before loading an initial state")
        state = np.asarray(state, dtype=float)
        if state.shape == (1 + self.original_nq + self.original_nv,):
            state = self._place(state)
        elif state.shape != (1 + self.original_nq + self.original_nv + 13,):
            raise ValueError("State length matches neither original nor augmented LIBERO model")
        # Preserve expanded states verbatim, e.g. when replaying the decoy's motion.
        return self._wrapped.set_init_state(state)

    def set_state(self, state):
        state = np.asarray(state, dtype=float)
        if state.shape != (1 + self.original_nq + self.original_nv + 13,):
            raise ValueError("Use set_init_state to extend an original benchmark state")
        self._wrapped.set_state(state)

    def decoy_metadata(self):
        if not self._ready:
            raise RuntimeError("Decoy metadata is available after reset")
        return copy.deepcopy(self._metadata)


def make_decoy_env(task, model_family, resolution=256, *, source_instance="akita_black_bowl_1",
                   decoy_instance="decoy_black_bowl", position=None, clearance=.015, seed=0):
    """Create the regular task plus a new bowl; caller then reset/set_init_state."""
    from experiments.robot.libero.libero_utils import get_libero_env
    env, instruction = get_libero_env(task, model_family, resolution)
    try:
        wrapped = AddedDecoyEnv(env, source_instance=source_instance, decoy_instance=decoy_instance,
                               position=position, clearance=clearance, seed=seed)
    except Exception:
        env.close()
        raise
    return wrapped, instruction
