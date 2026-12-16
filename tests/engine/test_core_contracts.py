"""CPU contracts for parameter meaning, historical commands and relocation.

Run from VLADecoy: PYTHONPATH=src python -B -m unittest discover -s tests/engine -p 'test_core*.py'
No simulation, model allocation or optimizer updates occur.
"""
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest

from decoy_attack.config import HORIZONS, Request, state_ids
from decoy_attack.engine import plan
from decoy_attack.layout import Project
from decoy_attack.profiles import catalogue, configuration


ROOT = Path(__file__).resolve().parents[2]


def options(command):
    start = command.index("--pretrained_checkpoint")
    values = command[start:]
    if len(values) % 2:
        raise AssertionError("Engine option list has an odd number of elements")
    return dict(zip(values[::2], values[1::2]))


class CoreContracts(unittest.TestCase):
    def test_no_gpu_import(self):
        self.assertNotIn("torch", sys.modules)

    def test_suite_horizons_match_preserved_engine(self):
        file = ROOT / "vendor/tex3d/openvla/experiments/robot/libero/tex3d_decoy_tasks.py"
        if not file.exists():
            self.skipTest("Engine has not yet been packaged")
        spec = importlib.util.spec_from_file_location("contract_task_metadata", file)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        self.assertEqual(HORIZONS, module.SUITE_HORIZONS)

    def test_state_panel_rejects_overlap_and_invalid_ids(self):
        self.assertEqual(state_ids("0,10-12"), (0, 10, 11, 12))
        for value in ("0,0", "0-9,9", "50", "4-1", (), (True,)):
            with self.assertRaises(ValueError):
                state_ids(value)

    def test_seed_is_object_static_recipe_not_legacy_spatial(self):
        request = Request("seed", "object", 0, "outputs/runs/cpu_only")
        cfg, _ = configuration(request)
        self.assertEqual(cfg["attack_iters"], 5000)
        self.assertEqual(cfg["num_frames_to_attack"], 20)
        self.assertFalse(cfg["decoy_adaptive"])
        self.assertEqual(cfg["attack_epsilon"], 241 / 255)
        with self.assertRaises(ValueError):
            Request("seed", "spatial", 0, "outputs/runs/cpu_only")

    def test_refresh_and_full_phase_are_independent_100_update_recipes(self):
        for mode, refresh in (("full_phase", 0), ("refresh", 50)):
            cfg, _ = configuration(Request("adapt", "object", 1, "outputs/runs/cpu_only", "seed.npy", mode))
            self.assertEqual((cfg["attack_iters"], cfg["decoy_refresh_every"]), (100, refresh))
            self.assertTrue(cfg["decoy_adaptive"])
            self.assertEqual(cfg["num_frames_to_attack"], 4)
            self.assertEqual((cfg["decoy_sample_stride"], cfg["decoy_max_frames_per_state"]), (10, 12))

    def test_evaluation_cannot_optimize(self):
        cfg, _ = configuration(Request("evaluate", "spatial", 0, "outputs/runs/cpu_only", "seed.npy"))
        self.assertEqual(cfg["attack_iters"], 0)
        self.assertEqual(cfg["decoy_refresh_every"], 0)
        self.assertFalse(cfg["decoy_adaptive"])
        self.assertIsNone(cfg["decoy_position"])
        cfg1, _ = configuration(Request("evaluate", "spatial", 1, "outputs/runs/cpu_only", "seed.npy"))
        self.assertEqual(cfg1["decoy_position"], [0.22, 0.22, 0.9010042002009947])

    def test_all_suites_and_tasks_have_two_adaptation_profiles(self):
        book = catalogue()
        for suite in HORIZONS:
            for task in range(10):
                for mode in ("full_phase", "refresh"):
                    row = book["profiles"][f"{suite}/{task}/{mode}"]
                    self.assertEqual(row["config"]["task_suite_name"], suite)
                    self.assertEqual(row["config"]["task_id"], task)
                    if suite == "libero_10":
                        self.assertEqual("recorded_configuration", row["configuration_status"])

    def test_original_profiles_are_not_mutated(self):
        before = catalogue()
        cfg, _ = configuration(Request("evaluate", "object", 0, "outputs/runs/cpu_only"))
        cfg["decoy_position"][0] = 200
        self.assertEqual(catalogue(), before)

    def test_commands_retain_historical_nonpath_parameters(self):
        project = Project.discover(ROOT)
        if not (project.engine / "reproduction/run_decoy_exact.py").exists():
            self.skipTest("Engine has not yet been packaged")
        cases = [
            (Request("seed", "object", 0, "outputs/runs/cpu_contract_seed"),
             "object_seed_ablation_tasks0_6_20261021_01/jobs/b_seed_5000/attempt_001/command.json"),
            (Request("adapt", "object", 1, "outputs/runs/cpu_contract_adapt", "test_seed.npy"),
             "object_seed_ablation_all10_20261021_01/jobs/b_task_01_full_phase_train/attempt_001/command.json"),
            (Request("evaluate", "spatial", 0, "outputs/runs/cpu_contract_eval", "test_seed.npy", spatial_version="current", states=tuple(range(10))),
             "spatial_seed_only_all10_20261021_01/jobs/task_00_seed_only_eval_00/attempt_001/command.json")]
        compared = 0
        path_flags = {"--pretrained_checkpoint", "--load_texture_path", "--decoy_init_texture_path"}
        for request, source in cases:
            old = project.archive / source
            if not old.is_file():
                continue
            new = plan(project, request)
            expected, actual = options(json.loads(old.read_text())), options(new["command"])
            self.assertEqual({k: v for k, v in expected.items() if k not in path_flags},
                             {k: v for k, v in actual.items() if k not in path_flags})
            self.assertFalse(project.path(request.output).exists())
            compared += 1
        if not compared:
            self.skipTest("Historical archive has not yet been packaged")

    def test_paths_follow_relocated_root(self):
        with tempfile.TemporaryDirectory() as directory:
            project = Project.discover(directory)
            self.assertEqual(project.checkpoint("libero_10"), Path(directory) / "assets/models/openvla-7b-finetuned-libero-10")
            self.assertEqual(project.path("outputs/runs/example"), Path(directory) / "outputs/runs/example")


if __name__ == "__main__":
    unittest.main()
