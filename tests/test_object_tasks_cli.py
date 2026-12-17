"""Entry-point contracts for project-local ordinary Object task execution."""

from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from decoy_attack.layout import Project
from vladecoy import cli, object_tasks_cli


class ObjectTaskCommands(unittest.TestCase):
    def setUp(self):
        self.temporary = TemporaryDirectory(prefix="VLADecoy task commands ")
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.project = Project(self.root)
        self.project.python.parent.mkdir(parents=True)
        self.project.python.write_text("test interpreter placeholder\n")
        (self.root / "scripts").mkdir()
        for name in ("build_extended_object_tasks.py", "validate_extended_object_goals.py",
                     "run_extended_object_eval.py"):
            (self.root / "scripts" / name).write_text("pass\n")

    def parse(self, *args):
        return cli.parser().parse_args(["object-tasks", *args])

    def call(self, *args):
        with patch.object(object_tasks_cli.subprocess, "run") as run:
            report = object_tasks_cli.invoke(self.parse(*args), self.project)
        return report, run.call_args

    def test_list_is_lightweight_and_preserves_original_task_ids(self):
        with patch.object(object_tasks_cli.subprocess, "run") as run:
            report = object_tasks_cli.invoke(self.parse("list"), self.project)
        run.assert_not_called()
        self.assertEqual(report["original_task_ids"], list(range(10)))
        self.assertEqual(report["new_task_ids"], list(range(10, 15)))
        self.assertEqual([row["task_id"] for row in report["tasks"]], list(range(10, 15)))
        self.assertTrue(all("basket" in row["language"] for row in report["tasks"]))

    def test_build_uses_project_paths_and_sanitized_runtime_from_any_cwd(self):
        with TemporaryDirectory() as other:
            previous = Path.cwd()
            try:
                os.chdir(other)
                with patch.dict(os.environ, {"PYTHONHOME": "/wrong/python", "PYTHONPATH": "/wrong/import",
                                             "LD_PRELOAD": "/wrong/library", "LD_LIBRARY_PATH": "/wrong/libs",
                                             "LIBERO_CONFIG_PATH": "/wrong/config", "CPATH": "/wrong/headers"}):
                    report, called = self.call("build", "--output", "outputs/new task", "--num-states", "4",
                                               "--seed", "9", "--gpu", "5")
            finally:
                os.chdir(previous)
        command = called.args[0]
        self.assertEqual(command[:3], [str(self.project.python), "-B",
                                      str(self.root / "scripts/build_extended_object_tasks.py")])
        self.assertEqual(command[command.index("--output") + 1], str(self.root / "outputs/new task"))
        self.assertEqual(command[command.index("--num-states") + 1], "4")
        self.assertEqual(command[command.index("--gpu") + 1], "5")
        self.assertEqual(called.kwargs["cwd"], self.root)
        self.assertTrue(called.kwargs["check"])
        self.assertFalse(called.kwargs.get("shell", False))
        env = called.kwargs["env"]
        self.assertNotIn("PYTHONHOME", env)
        self.assertNotIn("LIBERO_CONFIG_PATH", env)
        self.assertNotIn("CPATH", env)
        self.assertNotIn("/wrong/", env["PYTHONPATH"] + env["LD_PRELOAD"] + env["LD_LIBRARY_PATH"])
        self.assertEqual(env["PYTHONNOUSERSITE"], "1")
        self.assertEqual(env["CONDA_PREFIX"], str(self.project.python.parent.parent))
        self.assertEqual(report["output"], "outputs/new task")

    def test_validate_forwards_task_directory_and_physical_check_settings(self):
        _, called = self.call("validate", "--tasks-dir", "outputs/custom tasks", "--settle-steps", "80",
                              "--drop-height", "0.15")
        command = called.args[0]
        self.assertEqual(Path(command[2]).name, "validate_extended_object_goals.py")
        self.assertEqual(command[command.index("--tasks") + 1], str(self.root / "outputs/custom tasks"))
        self.assertEqual(command[command.index("--settle-steps") + 1], "80")
        self.assertEqual(command[command.index("--drop-height") + 1], "0.15")

    def test_evaluate_accepts_original_and_new_ids_and_uses_local_resources(self):
        report, called = self.call("evaluate", "--task-ids", "0,10-14", "--episodes", "2", "--state-id", "1",
                                  "--max-steps", "7", "--gpu", "6")
        command = called.args[0]
        self.assertEqual(Path(command[2]).name, "run_extended_object_eval.py")
        self.assertEqual(command[command.index("--task-ids") + 1], "0,10,11,12,13,14")
        self.assertEqual(command[command.index("--checkpoint") + 1], str(self.project.checkpoint("libero_object")))
        self.assertEqual(command[command.index("--openvla-source") + 1],
                         str(self.project.bundle / "vendor/openvla"))
        self.assertEqual(command[command.index("--libero-root") + 1], str(self.project.bundle / "vendor/libero"))
        self.assertEqual(command[command.index("--max-steps") + 1], "7")
        self.assertEqual(command[command.index("--state-id") + 1], "1")
        self.assertEqual(report["output"], "outputs/runs/object_pick_place_eval")

    def test_python_override_retains_virtualenv_symlink(self):
        binary = self.root / "my environment/bin/python"
        binary.parent.mkdir(parents=True)
        binary.symlink_to(sys.executable)
        _, called = self.call("build", "--python", "my environment/bin/python")
        self.assertEqual(called.args[0][0], str(binary))
        self.assertEqual(called.kwargs["env"]["CONDA_PREFIX"], str(binary.parent.parent))

    def test_rejects_invalid_new_ids_and_preserves_historical_cli_limit(self):
        for ids in ("15", "10,10", "14-10", "-1"):
            with self.subTest(ids=ids), redirect_stderr(StringIO()), self.assertRaises(SystemExit):
                self.parse("evaluate", "--task-ids", ids)
        historical = cli.parser().parse_args(["replay", "--tasks", "10"])
        with self.assertRaisesRegex(ValueError, "0..9"):
            cli.invoke(historical)

    def test_failed_worker_does_not_report_completion(self):
        error = subprocess.CalledProcessError(7, ["fake-worker"])
        with patch.object(object_tasks_cli.Project, "discover", return_value=self.project), \
             patch.object(object_tasks_cli.subprocess, "run", side_effect=error), \
             redirect_stdout(StringIO()) as stdout, redirect_stderr(StringIO()) as stderr:
            status = cli.main(["object-tasks", "build"])
        self.assertEqual(status, 2)
        self.assertNotIn('"status": "complete"', stdout.getvalue())
        self.assertIn("non-zero exit status 7", stderr.getvalue())


if __name__ == "__main__":
    unittest.main()
