"""CPU-only checks for OFT evaluation bookkeeping and checkpoint isolation."""

import argparse
import importlib.util
import io
import json
import math
from pathlib import Path
import tempfile
import unittest


SCRIPT = Path(__file__).resolve().parents[1] / "scripts/run_oft_clean_eval.py"
SPEC = importlib.util.spec_from_file_location("oft_clean_eval", SCRIPT)
runner = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(runner)


class CleanEvalTests(unittest.TestCase):
    def test_indices_reject_duplicates_negative_and_descending(self):
        self.assertEqual(runner.parse_indices("0-2,5"), [0, 1, 2, 5])
        for value in ("0,0", "-1", "2-0", "", "abc"):
            with self.subTest(value=value), self.assertRaises(argparse.ArgumentTypeError):
                runner.parse_indices(value)

    def test_nonfinite_or_wrong_shape_actions_rejected(self):
        actions = [[0.0] * 7 for _ in range(8)]
        self.assertEqual(runner.validate_action_chunk(actions), actions)
        for bad in (actions[:7], [[0] * 6 for _ in range(8)], [[math.nan] * 7 for _ in range(8)]):
            with self.assertRaises(ValueError):
                runner.validate_action_chunk(bad)

    def test_action_audit_returns_original_actions_and_writes_actual_values(self):
        actions = [[0.25] * 7 for _ in range(8)]
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            audit = runner.ActionAudit(lambda *a, **k: actions, output, 8, 7)
            self.assertIs(audit(), actions)
            report = json.loads((output / "inference_check.json").read_text())
            self.assertEqual(report["actions_before_environment_processing"], actions)
            self.assertEqual(audit.calls, 1)

    def test_upstream_swallowed_errors_are_separate_from_task_failure(self):
        stream = io.StringIO()
        log = runner.EpisodeLog(stream)
        log.write("Episode error: broken simulator\n")
        log.flush()
        self.assertEqual(log.errors, ["broken simulator"])
        self.assertIn("Episode error:", stream.getvalue())
        records = [{"status": status} for status in ("success", "failure", "error")]
        summary = runner.summarize(records, 4)
        self.assertEqual(summary["errors"], 1)
        self.assertEqual(summary["task_failures"], 1)
        self.assertEqual(summary["success_rate_all_attempted"], 1 / 3)
        self.assertEqual(summary["success_rate_completed"], 1 / 2)
        self.assertFalse(summary["evaluation_complete"])

    def test_checkpoint_metadata_is_private_and_tensor_symlinks_relative(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "original"
            source.mkdir()
            (source / "config.json").write_text('{"original": true}')
            (source / "model.safetensors").write_bytes(b"fake tensor data")
            (source / "modeling_prismatic.py").write_text("original = True\n")
            destination = root / "worker/checkpoint"
            runner.isolate_checkpoint(source, destination)
            (destination / "config.json").write_text('{"changed": true}')
            (destination / "modeling_prismatic.py").write_text("changed = True\n")
            self.assertTrue(json.loads((source / "config.json").read_text())["original"])
            self.assertEqual((source / "modeling_prismatic.py").read_text(), "original = True\n")
            tensor = destination / "model.safetensors"
            self.assertTrue(tensor.is_symlink())
            self.assertFalse(tensor.readlink().is_absolute())
            self.assertEqual(tensor.read_bytes(), b"fake tensor data")

    def test_project_relative_paths_and_defaults(self):
        self.assertEqual(runner.project_path("outputs/test"), runner.PROJECT_ROOT / "outputs/test")
        args = runner.parse_args([])
        self.assertEqual(args.task_ids, list(range(10)))
        self.assertEqual(args.init_indices, list(range(5)))
        self.assertEqual(args.seed, 7)
        self.assertEqual(runner.parse_args(["--init-indices", "2,4"]).init_indices, [2, 4])


if __name__ == "__main__":
    unittest.main()
