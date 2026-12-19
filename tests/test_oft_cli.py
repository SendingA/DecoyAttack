"""Project entry point and isolation checks for OpenVLA-OFT."""
import contextlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from decoy_attack.layout import Project
from vladecoy import cli
from vladecoy.oft import cli as oft


class OFTCommands(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.project = Project(self.root)

    def invoke(self, *args):
        return oft.invoke(cli.parser().parse_args(["oft", *args]), self.project)

    def test_four_suites_are_plannable_without_assets_or_gpu(self):
        with patch.object(subprocess, "run", side_effect=AssertionError("unexpected process")):
            report = self.invoke("paired", "--states", "0,10", "--tasks", "0-2")
        self.assertEqual(report["expected_episodes"], 48)
        self.assertEqual(len(report["commands"]), 4)
        self.assertEqual(report["suites"][-1], "libero_10")
        self.assertFalse(any(self.root.iterdir()))
        for cmd in report["commands"]:
            self.assertEqual(cmd[0], "environment/conda_envs/oft-local/bin/python")
            self.assertFalse(any(v.startswith("../") for v in cmd))

    def test_wrist_mode_is_forwarded_for_clean_and_paired_evaluations(self):
        for action in ("clean", "paired"):
            with self.subTest(action=action):
                report = self.invoke(action, "--suite", "spatial", "--tasks", "0",
                                     "--states", "0", "--wrist-mode", "blocked")
                self.assertEqual(report["wrist_mode"], "blocked")
                command = report["commands"][0]
                self.assertEqual(command[command.index("--wrist-mode") + 1], "blocked")

    def test_invalid_plans_fail_before_launch(self):
        for args in (("--tasks", "10"), ("--states", "50"), ("--name", "../escape"),
                     ("--suite", "long", "libero_10"), ("--checkpoint", "one-model"),
                     ("--gpu", "-1"), ("--execute",), ("--decoy-clearance", "nan")):
            with self.subTest(args=args), self.assertRaises(ValueError):
                self.invoke("paired", *args)

    def test_download_does_not_start_in_plan_mode(self):
        report = self.invoke("download", "--suite", "Goal", "--metadata-only")
        self.assertEqual(report["status"], "planned")
        self.assertIn("--metadata-only", report["commands"][0])
        self.assertIn("libero_goal", report["commands"][0])
        self.assertFalse(any(self.root.iterdir()))

    def test_clean_worker_preserves_venv_and_does_not_inherit_foreign_libraries(self):
        python = self.root / oft.PYTHON
        python.parent.mkdir(parents=True)
        python.symlink_to(sys.executable)
        worker = self.root / "outputs/runs/local/libero_object"
        worker.mkdir(parents=True)
        (worker / "summary.json").write_text('{"completed_episodes":1}')
        (worker / "manifest.json").write_text("{}")
        admission = unittest.mock.Mock()
        with patch.dict(sys.modules, {"decoy_gpu_admission": admission}), \
             patch("decoy_attack.engine.helpers"), patch.object(subprocess, "run") as process, \
             patch.dict(os.environ, {"PYTHONPATH": "/other", "LD_PRELOAD": "/other.so"}):
            process.return_value.returncode = 0
            result = self.invoke("clean", "--suite", "object", "--name", "local", "--gpu", "3",
                                 "--states", "0", "--tasks", "0", "--execute", "--resume")
        self.assertEqual(result["results"][0]["completed_episodes"], 1)
        admission.admit_gpu.assert_called_once_with(3)
        invocation = process.call_args
        self.assertEqual(invocation.kwargs["cwd"], self.root)
        self.assertNotIn("PYTHONPATH", invocation.kwargs["env"])
        self.assertNotIn("LD_PRELOAD", invocation.kwargs["env"])
        self.assertEqual(invocation.args[0][0], oft.PYTHON)
        self.assertIn("--resume", invocation.args[0])

    def test_offline_entry_point_from_unrelated_directory(self):
        entry = Path(__file__).resolve().parents[1] / "vladecoy"
        result = subprocess.run([entry, "oft", "paired", "--suite", "spatial", "--tasks", "0",
                                 "--states", "0", "--fixed-texture", "my fixed image.png"],
                                capture_output=True, text=True, cwd=self.root, check=True)
        plan = json.loads(result.stdout)
        self.assertIn("my fixed image.png", plan["commands"][0])
        self.assertEqual(plan["expected_episodes"], 2)
        self.assertEqual(plan["status"], "planned")

    def test_failed_checks_are_visible_in_exit_code(self):
        with patch.object(oft, "doctor", return_value={"status": "blocked"}), \
             contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(cli.main(["oft", "doctor"]), 1)

    def test_summary_cannot_overwrite_source_or_leave_output_tree(self):
        for name in ("data/raw", "outputs/runs/example"):
            with self.subTest(name=name), self.assertRaises(ValueError):
                self.invoke("summarize", "--runs", "outputs/runs/example", "--output", name)


if __name__ == "__main__":
    unittest.main()
