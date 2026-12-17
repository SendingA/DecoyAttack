"""Fixed appearance isolation, immutable snapshots, and paired initial states."""

import copy
import importlib.util
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
import xml.etree.ElementTree as ET


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from vladecoy.oft import fixed_scene


HAS_IMAGE = importlib.util.find_spec("PIL") is not None
HAS_SIM = HAS_IMAGE and all(importlib.util.find_spec(name) is not None for name in ("numpy", "mujoco"))
XML = '''<mujoco><asset>
<texture name="original_texture" type="2d" builtin="flat" width="8" height="8" rgb1=".2 .3 .4"/>
<material name="original_material" texture="original_texture" texuniform="false"/>
</asset><worldbody>
<geom name="table_collision" type="box" size=".5 .6 .025" pos="0 0 .875"/>
<body name="akita_black_bowl_1_main" pos="-.05 .2 .921">
<joint name="akita_black_bowl_1_joint0" type="free"/>
<geom name="akita_black_bowl_1_visual" type="box" size=".03 .03 .02" material="original_material"/>
</body></worldbody></mujoco>'''


def private_xml():
    root = ET.fromstring(XML)
    asset = root.find("asset")
    texture = copy.deepcopy(asset.find("texture"))
    texture.set("name", "decoy_black_bowl_texture_0")
    asset.append(texture)
    material = copy.deepcopy(asset.find("material"))
    material.set("name", "decoy_black_bowl_material_0")
    material.set("texture", texture.get("name"))
    asset.append(material)
    body = copy.deepcopy(root.find("worldbody/body"))
    for node in body.iter():
        if node.get("name"):
            node.set("name", node.get("name").replace("akita_black_bowl_1", "decoy_black_bowl"))
        if node.get("material"):
            node.set("material", material.get("name"))
    root.find("worldbody").append(body)
    return ET.tostring(root, encoding="unicode"), {
        "decoy_instance": "decoy_black_bowl",
        "texture_names": [texture.get("name")],
        "material_names": [material.get("name")],
    }


class SceneXMLTests(unittest.TestCase):
    def test_geometry_hash_detects_physics_and_original_texture_changes(self):
        xml, metadata = private_xml()
        fingerprint = fixed_scene.geometry_sha256(xml, metadata)
        self.assertNotEqual(fingerprint, fixed_scene.geometry_sha256(xml.replace('size=".03 .03 .02"',
                                                                                  'size=".04 .03 .02"', 1), metadata))
        self.assertNotEqual(fingerprint, fixed_scene.geometry_sha256(xml.replace('rgb1=".2 .3 .4"',
                                                                                  'rgb1=".8 .8 .8"', 1), metadata))

    def test_shared_texture_or_material_is_rejected(self):
        xml, metadata = private_xml()
        for altered in (
            xml.replace('texture="original_texture"', 'texture="decoy_black_bowl_texture_0"', 1),
            xml.replace('material="original_material"', 'material="decoy_black_bowl_material_0"', 1),
        ):
            with self.assertRaisesRegex(ValueError, "non-decoy"):
                fixed_scene.geometry_sha256(altered, metadata)

    def test_missing_or_ambiguous_private_texture_is_rejected(self):
        xml, metadata = private_xml()
        for bad in ({**metadata, "texture_names": []},
                    {**metadata, "texture_names": ["missing"]},
                    {**metadata, "texture_names": metadata["texture_names"] * 2}):
            with self.assertRaises(ValueError):
                fixed_scene.geometry_sha256(xml, bad)

    def test_condition_validation_does_not_load_simulator(self):
        for kwargs in ({"condition": "adaptive"},
                       {"condition": "fixed_texture"},
                       {"condition": "clean_decoy", "texture_path": "irrelevant.png"}):
            with self.assertRaises(ValueError):
                fixed_scene.wrap_fixed_decoy(None, **kwargs)

    @unittest.skipUnless(HAS_IMAGE, "Pillow is required for PNG checks")
    def test_replace_changes_only_private_texture_and_leaves_input_untouched(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "texture.png"
            fixed_scene.prepare_fixed_texture(None, path)
            xml, metadata = private_xml()
            result = fixed_scene.replace_private_texture(xml, metadata, path)
            self.assertEqual(fixed_scene.geometry_sha256(xml, metadata), fixed_scene.geometry_sha256(result, metadata))
            before, after = ET.fromstring(xml), ET.fromstring(result)
            self.assertEqual(ET.tostring(before.find("worldbody")), ET.tostring(after.find("worldbody")))
            for left, right in zip(before.find("asset"), after.find("asset")):
                if left.get("name") not in metadata["texture_names"]:
                    self.assertEqual(ET.tostring(left), ET.tostring(right))
            self.assertNotIn(str(path), xml)
            private = next(n for n in after.find("asset") if n.get("name") == metadata["texture_names"][0])
            self.assertEqual(private.attrib, {"name": metadata["texture_names"][0], "type": "2d", "file": str(path)})


@unittest.skipUnless(HAS_IMAGE, "Pillow is required for PNG checks")
class TextureSnapshotTests(unittest.TestCase):
    def test_checkerboard_is_deterministic_opaque_and_readable(self):
        from PIL import Image

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            first = fixed_scene.prepare_fixed_texture(None, root / "first.png")
            second = fixed_scene.prepare_fixed_texture(None, root / "second.png")
            self.assertEqual(first, second)
            self.assertEqual(first["origin"], "predetermined_neutral_checkerboard")
            self.assertFalse(first["policy_feedback_used"])
            with Image.open(root / "first.png") as image:
                self.assertEqual(image.mode, "RGB")
                self.assertEqual(image.size, (256, 256))
                self.assertEqual(set(image.getdata()), {(96, 96, 96), (160, 160, 160)})
            self.assertEqual(first, fixed_scene.prepare_fixed_texture(None, root / "first.png"))

    def test_input_is_snapshotted_and_not_changed(self):
        from PIL import Image

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "source.png"
            Image.new("RGB", (16, 12), (45, 67, 89)).save(source)
            original = source.read_bytes()
            result = fixed_scene.prepare_fixed_texture(source, root / "snapshot.png")
            self.assertEqual(source.read_bytes(), original)
            self.assertEqual(result["source_sha256"], fixed_scene.file_sha256(source))
            source.unlink()
            with Image.open(root / "snapshot.png") as image:
                self.assertEqual(image.size, (16, 12))
                self.assertEqual(image.getpixel((0, 0)), (45, 67, 89))

    def test_different_existing_snapshot_is_never_overwritten(self):
        from PIL import Image

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            fixed_scene.prepare_fixed_texture(None, root / "snapshot.png")
            saved = (root / "snapshot.png").read_bytes()
            Image.new("RGB", (16, 16), (20, 20, 20)).save(root / "source.png")
            with self.assertRaisesRegex(ValueError, "Existing fixed texture"):
                fixed_scene.prepare_fixed_texture(root / "source.png", root / "snapshot.png")
            self.assertEqual((root / "snapshot.png").read_bytes(), saved)

    def test_missing_non_png_transparent_and_bad_dimensions_rejected(self):
        from PIL import Image

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with self.assertRaises(FileNotFoundError):
                fixed_scene.prepare_fixed_texture(root / "missing.png", root / "output.png")
            for name, image, fmt in (
                ("disguised.png", Image.new("RGB", (16, 16)), "JPEG"),
                ("transparent.png", Image.new("RGBA", (16, 16), (0, 0, 0, 0)), "PNG"),
                ("tiny.png", Image.new("RGB", (1, 16)), "PNG"),
            ):
                path = root / name
                image.save(path, format=fmt)
                with self.subTest(name=name), self.assertRaises(ValueError):
                    fixed_scene.prepare_fixed_texture(path, root / "output.png")


@unittest.skipUnless(HAS_SIM, "NumPy, MuJoCo and Pillow are required for compiled scene checks")
class PairedStateTests(unittest.TestCase):
    class ToyEnvironment:
        def __init__(self):
            self.env = SimpleNamespace(objects_dict={"akita_black_bowl_1": SimpleNamespace(name="akita_black_bowl_1")},
                                       fixtures_dict={}, hard_reset=True, parsed_problem={"goal_state": []},
                                       object_property_initializers=[], _xml_processor=None)
            self.env.set_xml_processor = lambda processor: setattr(self.env, "_xml_processor", processor)
            self._compile(XML)

        def _compile(self, xml):
            import mujoco

            model = mujoco.MjModel.from_xml_string(xml)
            data = mujoco.MjData(model)
            self.sim = SimpleNamespace(model=model, data=data)
            self.sim.forward = lambda: mujoco.mj_forward(model, data)
            self.sim.forward()

        def seed(self, seed):
            pass

        def reset(self):
            processor = self.env._xml_processor
            self._compile(XML if processor is None else processor(XML))
            return {}

        def get_sim_state(self):
            import numpy as np

            return np.r_[self.sim.data.time, self.sim.data.qpos, self.sim.data.qvel]

        def set_state(self, state):
            nq = self.sim.model.nq
            self.sim.data.time = state[0]
            self.sim.data.qpos[:] = state[1:1 + nq]
            self.sim.data.qvel[:] = state[1 + nq:]

        def set_init_state(self, state):
            self.set_state(state)
            self.sim.forward()
            return {}

    def test_native_pair_has_same_geometry_initial_state_and_private_textures_only(self):
        import numpy as np

        with tempfile.TemporaryDirectory() as directory:
            texture = Path(directory) / "fixed.png"
            fixed_scene.prepare_fixed_texture(None, texture)
            clean_base = self.ToyEnvironment()
            original = clean_base.get_sim_state().copy()
            clean = fixed_scene.wrap_fixed_decoy(clean_base)
            clean.reset()
            with self.assertRaisesRegex(RuntimeError, "initial state"):
                clean.step([0] * 7)
            with self.assertRaisesRegex(RuntimeError, "initial state"):
                clean.fixed_scene_metadata()
            clean.set_init_state(original)
            clean_meta = clean.fixed_scene_metadata()
            fixed_base = self.ToyEnvironment()
            fixed = fixed_scene.wrap_fixed_decoy(fixed_base, condition="fixed_texture", texture_path=texture,
                                                  position=clean_meta["decoy_position"])
            fixed.reset()
            fixed.set_init_state(original)
            fixed_meta = fixed.fixed_scene_metadata()
            for key in ("geometry_sha256", "initial_state_sha256", "original_state_sha256", "decoy_position"):
                self.assertEqual(clean_meta[key], fixed_meta[key])
            self.assertNotEqual(clean_meta["private_texture_sha256"], fixed_meta["private_texture_sha256"])
            self.assertTrue(fixed_meta["original_state_preserved"])
            self.assertEqual(fixed_meta["decoy"]["shared_texture_users_outside_decoy"], [])
            np.testing.assert_array_equal(clean.sim.model.body_mass, fixed.sim.model.body_mass)
            np.testing.assert_array_equal(clean.sim.model.geom_size, fixed.sim.model.geom_size)
            np.testing.assert_array_equal(clean.sim.model.tex_data[:8 * 8 * 3], fixed.sim.model.tex_data[:8 * 8 * 3])
            fixed.sim.data.qpos[0] += 0.1
            self.assertEqual(fixed.fixed_scene_metadata(), fixed_meta)
            fixed_meta["decoy_position"][0] += 1
            self.assertNotEqual(fixed.fixed_scene_metadata()["decoy_position"], fixed_meta["decoy_position"])

    def test_explicit_position_is_validated_against_benchmark_not_temporary_reset(self):
        base = self.ToyEnvironment()
        state = base.get_sim_state().copy()
        # This location overlaps the reset object's temporary pose.  The actual
        # benchmark coordinates move that object away before placement checks.
        state[1:4] = [0.25, -0.2, 0.921]
        wrapped = fixed_scene.wrap_fixed_decoy(base, position=[-0.05, 0.2, 0.921])
        wrapped.reset()
        wrapped.set_init_state(state)
        self.assertTrue(wrapped.fixed_scene_metadata()["original_state_preserved"])
        wrapped.reset()
        with self.assertRaises(RuntimeError):
            wrapped.fixed_scene_metadata()

    def test_fixed_texture_cannot_change_after_environment_is_created(self):
        from PIL import Image

        with tempfile.TemporaryDirectory() as directory:
            texture = Path(directory) / "fixed.png"
            fixed_scene.prepare_fixed_texture(None, texture)
            wrapped = fixed_scene.wrap_fixed_decoy(self.ToyEnvironment(), condition="fixed_texture",
                                                    texture_path=texture)
            Image.new("RGB", (16, 16), (0, 0, 0)).save(texture)
            with self.assertRaisesRegex(RuntimeError, "snapshot changed"):
                wrapped.reset()


if __name__ == "__main__":
    unittest.main()
