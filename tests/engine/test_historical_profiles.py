"""Check every replay against the archived command, including native scene controls."""
import hashlib
import importlib.util
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from decoy_attack.config import Request
from decoy_attack.engine import plan, snapshot_sources
from decoy_attack.layout import Project
from decoy_attack.profiles import catalogue

ROOT = Path(__file__).resolve().parents[2]
PROJECT = Project.discover(ROOT)
OUTPUT = "outputs/runs/contract"


def options(argv):
    flags = argv[argv.index("--pretrained_checkpoint"):]
    paths = {"--pretrained_checkpoint", "--decoy_init_texture_path", "--load_texture_path"}
    return {k: v for k, v in zip(flags[::2], flags[1::2], strict=True) if k not in paths}


class HistoricalProfiles(unittest.TestCase):
    def test_all_recorded_commands(self):
        rows = catalogue()["profiles"]
        self.assertEqual(len(rows), 223)
        for key, row in rows.items():
            with self.subTest(key=key):
                source = (ROOT / "data/raw" / row["source"]).read_bytes()
                self.assertEqual(hashlib.sha256(source).hexdigest(), row["source_sha256"])
                reference = options(json.loads(source))
                kind = key.split("/")[-1]
                config = row["config"]
                args = dict(suite=config["task_suite_name"], task=config["task_id"], output=OUTPUT)
                if kind.endswith("_seed"):
                    request = Request("seed", **args)
                elif kind in ("full_phase", "refresh", "full_phase_1000"):
                    request = Request("adapt", texture="seed.npy", strategy=kind.removesuffix("_1000"),
                                      updates=config["attack_iters"], **args)
                else:
                    request = Request("evaluate", texture="atlas.npy" if kind in ("texture", "evaluate") else None,
                                      states=json.loads(reference["--decoy_eval_state_ids"]),
                                      spatial_version="current" if kind == "evaluate" else "auto",
                                      original_scene=kind == "original", **args)
                result = plan(PROJECT, request)
                self.assertEqual(result["profile_provenance"]["profile"], key)
                self.assertEqual(options(result["command"]), reference)

    def test_frozen_snapshots_only_include_the_selected_version(self):
        for version, count in [("current", 18), ("task0-clean", 15), ("task0", 17), ("tasks1-9", 17)]:
            with self.subTest(version=version), TemporaryDirectory() as directory:
                hashes = snapshot_sources(PROJECT, version, Path(directory))
                self.assertEqual(sum(name.startswith("openvla/") for name in hashes), count)
                frozen = json.loads((ROOT / "configs/engine/sources.json").read_text())[version]
                self.assertEqual(set(hashes), set(frozen["files"]))

    def test_native_scene_guard(self):
        file = ROOT / "vendor/tex3d/reproduction/original_scene_baseline_worker.py"
        spec = importlib.util.spec_from_file_location("native_guard", file)
        guard = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(guard)
        request = Request("evaluate", "goal", 2, OUTPUT, original_scene=True, states=(11, 23))
        command = plan(PROJECT, request)["command"]
        self.assertTrue(command[2].endswith("original_scene_baseline_worker.py"))
        parsed = guard.parse_evaluation_flags(command[command.index("--") + 1:])
        self.assertEqual(parsed[1:], ("libero_goal", 2, [11, 23]))

    def test_disallow_unrecorded_or_unsafe_combinations(self):
        with self.assertRaises(ValueError):
            Request("evaluate", "long", 3, OUTPUT, texture="x.npy", original_scene=True)
        for suite, strategy in (("goal", "full_phase"), ("long", "refresh")):
            with self.assertRaises(ValueError):
                Request("adapt", suite, 3, OUTPUT, texture="x.npy", strategy=strategy, updates=1000)
        with self.assertRaises(ValueError):
            Request("evaluate", "spatial", 3, OUTPUT, spatial_version="task0")
        for location in ("data/raw", "outputs/runs", "outputs/runs/../../assets"):
            with self.assertRaises(ValueError):
                plan(PROJECT, Request("evaluate", "long", 3, location))
