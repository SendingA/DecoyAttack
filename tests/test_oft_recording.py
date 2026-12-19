"""Checkpoint identity, strict resume records, and normal inference audit tests.

Tiny fixture files and mocked inference modules keep these tests on CPU. NumPy
is used to exercise the real observation-copy and image/state hash contracts.
"""

import contextlib
from dataclasses import dataclass
import importlib.util
import io
import json
from pathlib import Path
import sys
import tempfile
from types import ModuleType, SimpleNamespace
import unittest
from unittest import mock

try:
    import numpy as np
except ModuleNotFoundError:
    np = None

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "src"))
from vladecoy.oft import recording
from vladecoy.oft.suites import get_suite

SPEC = importlib.util.spec_from_file_location("oft_recording_runner", PROJECT / "scripts/run_oft_clean_eval.py")
runner = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(runner)


class CheckpointIdentityTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.checkpoint = self.root / "checkpoint"
        self.checkpoint.mkdir()

    def checkpoint_fixture(self, suite="goal", no_noops=False):
        spec = get_suite(suite)
        key = spec["suite"] + ("_no_noops" if no_noops else "")
        for filename in ("config.json", "preprocessor_config.json", "tokenizer_config.json"):
            (self.checkpoint / filename).write_text("{}")
        (self.checkpoint / "dataset_statistics.json").write_text(json.dumps({key: {"action": {}, "proprio": {}}}))
        (self.checkpoint / "model.safetensors.index.json").write_text(json.dumps({
            "weight_map": {"tensor_a": "part1.safetensors", "tensor_b": "part2.safetensors"}}))
        for filename in ("part1.safetensors", "part2.safetensors"):
            (self.checkpoint / filename).write_bytes(b"fixture " * 128)
        for name in (spec["action_head_filename"], spec["proprio_projector_filename"]):
            (self.checkpoint / name).write_bytes(b"tiny component fixture")
        return spec

    def test_all_suite_components_and_normalization_keys(self):
        for suite in ("spatial", "object", "goal", "long"):
            for path in self.checkpoint.iterdir():
                path.unlink()
            spec = self.checkpoint_fixture(suite, no_noops=True)
            result = recording.checkpoint_identity(self.checkpoint, suite)
            self.assertEqual(result["normalization_key"], spec["suite"] + "_no_noops")
            self.assertEqual(result["indexed_shards"], ["part1.safetensors", "part2.safetensors"])
            self.assertIn("sha256", result["files"]["config.json"])
            self.assertNotIn("sha256", result["files"]["part1.safetensors"])
            self.assertIn("mtime_ns", result["files"]["part1.safetensors"])

    def test_wrong_suite_and_wrong_goal_component_step_fail(self):
        self.checkpoint_fixture("spatial")
        with self.assertRaisesRegex(ValueError, "matching suite"):
            recording.checkpoint_identity(self.checkpoint, "object")
        with self.assertRaisesRegex(ValueError, "50000"):
            recording.checkpoint_identity(self.checkpoint, "goal")

    def test_ambiguous_components_and_lfs_pointers_fail(self):
        self.checkpoint_fixture()
        extra = self.checkpoint / "action_head--150000_checkpoint.pt"
        extra.write_bytes(b"wrong component")
        with self.assertRaisesRegex(ValueError, "exactly"):
            recording.checkpoint_identity(self.checkpoint, "goal")
        extra.unlink()
        (self.checkpoint / "config.json").write_text("version https://git-lfs.github.com/spec/v1\n")
        with self.assertRaisesRegex(ValueError, "LFS pointer"):
            recording.checkpoint_identity(self.checkpoint, "goal")

    def test_missing_small_and_escaping_shards_fail(self):
        self.checkpoint_fixture()
        second = self.checkpoint / "part2.safetensors"
        second.unlink()
        with self.assertRaisesRegex(ValueError, "model shard"):
            recording.checkpoint_identity(self.checkpoint, "goal")
        second.write_bytes(b"incomplete")
        with self.assertRaisesRegex(ValueError, "model shard"):
            recording.checkpoint_identity(self.checkpoint, "goal")
        (self.root / "outside.safetensors").write_bytes(b"fixture " * 128)
        (self.checkpoint / "model.safetensors.index.json").write_text(json.dumps({
            "weight_map": {"tensor": "../outside.safetensors"}}))
        with self.assertRaisesRegex(ValueError, "escaping"):
            recording.checkpoint_identity(self.checkpoint, "goal")

    def test_empty_and_invalid_weight_maps_fail(self):
        self.checkpoint_fixture()
        for mapping in ({}, None, [], {"tensor": ""}, {"tensor": 7}):
            with self.subTest(mapping=mapping):
                (self.checkpoint / "model.safetensors.index.json").write_text(json.dumps({"weight_map": mapping}))
                with self.assertRaises(ValueError):
                    recording.checkpoint_identity(self.checkpoint, "goal")

    def test_isolation_copies_metadata_and_uses_relative_tensor_links(self):
        self.checkpoint_fixture()
        (self.checkpoint / "modeling_prismatic.py").write_text("original = True\n")
        destination = self.root / "run/checkpoint"
        rows = runner.isolate_checkpoint(self.checkpoint, destination)
        self.assertTrue(rows)
        for filename in ("config.json", "modeling_prismatic.py"):
            self.assertFalse((destination / filename).is_symlink())
        (destination / "config.json").write_text('{"private": true}')
        self.assertEqual((self.checkpoint / "config.json").read_text(), "{}")
        for filename in ("part1.safetensors", "action_head--50000_checkpoint.pt"):
            link = destination / filename
            self.assertTrue(link.is_symlink())
            self.assertFalse(link.readlink().is_absolute())
            self.assertEqual(link.resolve(), (self.checkpoint / filename).resolve())

    def test_isolation_rejects_existing_tensor_from_another_checkpoint(self):
        self.checkpoint_fixture()
        destination = self.root / "run/checkpoint"
        destination.mkdir(parents=True)
        (destination / "part1.safetensors").write_bytes(b"private unrelated tensor")
        with self.assertRaisesRegex(ValueError, "selected checkpoint"):
            runner.isolate_checkpoint(self.checkpoint, destination)

    def test_isolation_rejects_metadata_symlink_to_shared_original(self):
        self.checkpoint_fixture()
        destination = self.root / "run/checkpoint"
        destination.mkdir(parents=True)
        (destination / "config.json").symlink_to(self.checkpoint / "config.json")
        with self.assertRaises(ValueError):
            runner.isolate_checkpoint(self.checkpoint, destination)
        self.assertEqual((self.checkpoint / "config.json").read_text(), "{}")

    def test_source_fingerprint_covers_the_helper_loaded_in_this_checkout(self):
        from vladecoy.oft.fixed_scene import SCENE_HELPER

        # A source checkout can be audited without external model assets.
        record = recording.source_identity(PROJECT, self.root / "oft", self.root / "libero")
        helper_path = SCENE_HELPER.resolve().relative_to(PROJECT)
        self.assertIn("vendor", helper_path.parts)
        self.assertEqual(record["scene_helper"][str(helper_path)], recording.file_sha256(SCENE_HELPER))
        for name in ("fixed_scene", "recording", "paired_summary", "suites"):
            self.assertIn(f"src/vladecoy/oft/{name}.py", record["oft_eval"])


class ResumeRecordTests(unittest.TestCase):
    def setUp(self):
        self.identity = {"suite": "libero_goal", "task_ids": [0, 1], "init_indices": [0],
                         "seed": 7, "evaluation_mode": "fixed_texture_pair"}
        self.row = {"suite": "libero_goal", "task_id": 0, "init_index": 0,
                    "seed": 7, "environment_seed": 0, "condition": "clean_decoy",
                    "status": "success", "success": True, "errors": []}

    def test_pair_conditions_have_distinct_resume_keys(self):
        fixed = dict(self.row, condition="fixed_texture", status="failure", success=False)
        keys = recording.validate_existing_records([self.row, fixed], self.identity)
        self.assertEqual(keys, {(0, 0, "clean_decoy"), (0, 0, "fixed_texture")})
        error = dict(self.row, task_id=1, status="error", success=False, errors=["simulator failure"])
        self.assertIn((1, 0, "clean_decoy"), recording.validate_existing_records([error], self.identity))

    def test_duplicates_and_foreign_records_fail(self):
        with self.assertRaisesRegex(ValueError, "duplicate"):
            recording.validate_existing_records([self.row, dict(self.row)], self.identity)
        for changed in ({"task_id": 9}, {"init_index": 1}, {"condition": "original_clean"},
                        {"suite": "libero_object"}):
            with self.subTest(changed=changed), self.assertRaises(ValueError):
                recording.validate_existing_records([dict(self.row, **changed)], self.identity)

    def test_status_success_seed_and_runtime_errors_are_consistent(self):
        for changed in ({"status": "timeout"}, {"success": False}, {"seed": 42},
                        {"environment_seed": 7}, {"errors": ["error disguised as success"]},
                        {"status": "error", "success": False, "errors": []}):
            with self.subTest(changed=changed), self.assertRaises(ValueError):
                recording.validate_existing_records([dict(self.row, **changed)], self.identity)

    def test_boolean_and_noninteger_record_ids_or_seeds_fail(self):
        for changed in ({"task_id": False}, {"init_index": False}, {"seed": 7.0},
                        {"environment_seed": False}):
            with self.subTest(changed=changed), self.assertRaises(ValueError):
                recording.validate_existing_records([dict(self.row, **changed)], self.identity)

    def test_error_payload_must_be_an_explicit_string_list(self):
        for errors in (None, "simulator failure", [None], [""], [3]):
            with self.subTest(errors=errors), self.assertRaises(ValueError):
                recording.validate_existing_records([
                    dict(self.row, status="error", success=False, errors=errors)], self.identity)


@unittest.skipIf(np is None, "NumPy is required for observation and action checks")
class ActionAuditTests(unittest.TestCase):
    def test_blocked_wrist_reaches_policy_without_changing_scene_observation(self):
        observation = {"state": np.arange(8, dtype=np.float64),
                       "full_image": np.arange(8 * 9 * 3, dtype=np.uint8).reshape(8, 9, 3),
                       "wrist_image": np.arange(7 * 8 * 3, dtype=np.uint8).reshape(7, 8, 3)}
        original_wrist = observation["wrist_image"].copy()
        original_main = observation["full_image"].copy()
        seen = []

        def policy(cfg, model, obs, task):
            seen.append(obs)
            self.assertTrue(np.array_equal(obs["full_image"], original_main))
            self.assertTrue(np.all(obs["wrist_image"] == 127))
            self.assertEqual(obs["wrist_image"].dtype, np.uint8)
            obs["wrist_image"][:] = 0
            return np.zeros((8, 7), dtype=np.float32)

        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            audit = runner.ActionAudit(policy, output, 8, 7, wrist_mode="blocked")
            audit.begin_episode(None)
            audit(None, None, observation, "fixture task")
            self.assertEqual(len(seen), 1)
            self.assertIsNot(seen[0], observation)
            self.assertTrue(np.array_equal(observation["wrist_image"], original_wrist))
            self.assertTrue(np.array_equal(observation["full_image"], original_main))
            query = audit.queries[0]
            self.assertEqual(query["wrist_mode"], "blocked")
            self.assertEqual(query["source_image_sha256"]["wrist_image"],
                             recording.array_sha256(original_wrist))
            self.assertEqual(query["image_sha256"]["wrist_image"],
                             recording.array_sha256(np.full_like(original_wrist, 127)))
            self.assertEqual(query["image_sha256"]["full_image"],
                             recording.array_sha256(original_main))
            self.assertEqual(json.loads((output / "inference_check.json").read_text())["wrist_mode"],
                             "blocked")

    def test_raw_observation_is_snapshotted_before_upstream_mutates_it(self):
        observation = {"state": np.arange(8, dtype=np.float64),
                       "full_image": np.zeros((8, 9, 3), dtype=np.uint8),
                       "wrist_image": np.ones((7, 8, 3), dtype=np.uint8)}
        raw_state = observation["state"].tolist()
        image_hashes = {key: recording.array_sha256(observation[key]) for key in ("full_image", "wrist_image")}
        actions = np.full((8, 7), 0.25, dtype=np.float32)
        simulation_state = np.arange(5, dtype=np.float64)
        environment = SimpleNamespace(steps=10, get_sim_state=lambda: simulation_state)

        def mutating_policy(cfg, model, obs, task):
            obs["state"] = np.full(8, -1.0)
            obs["full_image"][:] = 255
            return actions

        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            audit = runner.ActionAudit(mutating_policy, output, 8, 7)
            audit.begin_episode(environment)
            result = audit(None, None, observation, "fixture task")
            self.assertIs(result, actions)
            record = audit.queries[0]
            self.assertEqual(record["raw_proprio"], raw_state)
            self.assertEqual(record["image_sha256"], image_hashes)
            self.assertEqual(record["state_sha256"], recording.array_sha256(simulation_state))
            self.assertEqual(record["simulation_steps"], 10)
            self.assertEqual(record["actions"], actions.tolist())
            self.assertEqual((audit.calls, audit.episode_calls), (1, 1))
            report = json.loads((output / "inference_check.json").read_text())
            self.assertEqual(report["shape"], [8, 7])
            audit.begin_episode(None)
            self.assertEqual((audit.calls, audit.episode_calls, audit.queries), (1, 0, []))

    def test_nonfinite_output_does_not_create_a_valid_query(self):
        with tempfile.TemporaryDirectory() as directory:
            audit = runner.ActionAudit(lambda **kwargs: np.full((8, 7), np.nan), Path(directory), 8, 7)
            with self.assertRaises(ValueError):
                audit(obs={"state": np.zeros(8)})
            self.assertEqual(audit.queries, [])
            self.assertEqual(audit.calls, 0)
            self.assertFalse((Path(directory) / "inference_check.json").exists())

    def test_array_hash_distinguishes_shape_dtype_and_pixel_content(self):
        value = np.arange(12, dtype=np.uint8)
        self.assertNotEqual(recording.array_sha256(value), recording.array_sha256(value.reshape(3, 4)))
        self.assertNotEqual(recording.array_sha256(value), recording.array_sha256(value.astype(np.int16)))
        self.assertEqual(recording.array_sha256(value), recording.array_sha256(value.copy()))


class RunnerConfigurationTests(unittest.TestCase):
    def test_suite_aliases_map_checkpoint_and_output_defaults(self):
        for name in ("spatial", "object", "goal", "long"):
            with self.subTest(suite=name):
                args = runner.parse_args(["--suite", name])
                self.assertEqual(args.suite, get_suite(name)["suite"])
                self.assertEqual(args.checkpoint, get_suite(name)["checkpoint_dir"])
                paired = runner.parse_args(["--suite", name, "--paired-textures"])
                self.assertTrue(paired.paired_textures)
                self.assertIn(paired.suite, paired.output)
        args = runner.parse_args(["--suite", "goal", "--checkpoint", "custom/checkpoint", "--output", "outputs/custom"])
        self.assertEqual(args.checkpoint, "custom/checkpoint")
        self.assertEqual(args.output, "outputs/custom")

    def test_invalid_pairing_geometry_and_indices_fail_at_cli(self):
        cases = (["--fixed-texture", "texture.png"], ["--decoy-position", "0", "0", "0"],
                 ["--paired-textures", "--decoy-position", "nan", "0", "0"],
                 ["--decoy-clearance", "-1"], ["--decoy-clearance", "inf"],
                 ["--task-ids", "10"], ["--init-indices", "-1"],
                 ["--trials-per-task", "0"], ["--gpu", "-1"],
                 ["--suite", "libero_90"])
        for args in cases:
            with self.subTest(args=args), contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                runner.parse_args(args)

    @unittest.skipIf(np is None, "NumPy is required for mocked rollout checks")
    def test_initial_state_out_of_bounds_is_fatal_and_never_starts_an_episode(self):
        @dataclass
        class Config:
            pretrained_checkpoint: str
            task_suite_name: str
            num_trials_per_task: int
            seed: int
            local_log_dir: str
            use_wandb: bool

        upstream = ModuleType("experiments.robot.libero.run_libero_eval")
        upstream.GenerateConfig = Config
        upstream.set_seed_everywhere = mock.Mock()
        upstream.validate_config = mock.Mock()
        upstream.initialize_model = mock.Mock(return_value=(None,) * 5)
        original_action = mock.Mock()
        upstream.get_action = original_action
        upstream.get_image_resize_size = mock.Mock(return_value=224)
        upstream.run_episode = mock.Mock()
        upstream.get_libero_env = mock.Mock()
        suite = SimpleNamespace(get_task=lambda index: SimpleNamespace(name="task", language="fixture"),
                                get_task_init_states=lambda index: np.zeros((1, 5)))
        upstream.benchmark = SimpleNamespace(get_benchmark_dict=lambda: {"libero_goal": lambda: suite})
        leaf = ModuleType("experiments.robot.libero")
        leaf.run_libero_eval = upstream
        modules = {
            "tensorflow": SimpleNamespace(config=SimpleNamespace(set_visible_devices=mock.Mock())),
            "torch": SimpleNamespace(__version__="fixture", version=SimpleNamespace(cuda="fixture"),
                                     cuda=SimpleNamespace(get_device_name=lambda index: "fixture")),
            "experiments": ModuleType("experiments"), "experiments.robot": ModuleType("experiments.robot"),
            "experiments.robot.libero": leaf, "experiments.robot.libero.run_libero_eval": upstream,
            "prismatic": ModuleType("prismatic"), "prismatic.vla": ModuleType("prismatic.vla"),
            "prismatic.vla.constants": SimpleNamespace(ACTION_DIM=7, NUM_ACTIONS_CHUNK=8),
        }
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            checkpoint = root / "checkpoint"
            checkpoint.mkdir()
            (checkpoint / "config.json").write_text("{}")
            for relpath in ("oft/experiments/robot/libero/run_libero_eval.py",
                            "oft/prismatic/models/action_heads.py", "libero/libero/libero/benchmark/__init__.py"):
                file = root / relpath
                file.parent.mkdir(parents=True, exist_ok=True)
                file.touch()
            output = root / "output"
            args = ["--suite", "goal", "--task-ids", "0", "--init-indices", "1",
                    "--oft-source", str(root / "oft"), "--libero-root", str(root / "libero"),
                    "--checkpoint", str(checkpoint), "--output", str(output)]
            with (mock.patch.dict(sys.modules, modules),
                  mock.patch.object(runner, "checkpoint_identity", return_value={}),
                  mock.patch.object(runner, "source_identity", return_value={}),
                  mock.patch.object(runner, "git_revision", return_value="fixture"),
                  mock.patch.object(runner, "configure_runtime"),
                  contextlib.redirect_stderr(io.StringIO())):
                result = runner.main(args)
            self.assertEqual(result, 1)
            summary = json.loads((output / "summary.json").read_text())
            self.assertIn("IndexError", summary["fatal_error"])
            self.assertEqual(summary["attempted_episodes"], 0)
            self.assertEqual(summary["successes"], 0)
            self.assertIs(upstream.get_action, original_action)
            upstream.run_episode.assert_not_called()
            upstream.get_libero_env.assert_not_called()


if __name__ == "__main__":
    unittest.main()
