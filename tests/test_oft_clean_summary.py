"""Aggregation checks use synthetic records, never policy execution."""

import contextlib
import importlib.util
import io
import json
from pathlib import Path
import tempfile
import unittest


SCRIPT = Path(__file__).resolve().parents[1] / "scripts/summarize_oft_clean_eval.py"
SPEC = importlib.util.spec_from_file_location("oft_clean_summary", SCRIPT)
summary = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(summary)


class SummaryTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def worker(self, name, tasks, inits=range(5), error=None, suite="libero_spatial"):
        worker = self.root / name
        worker.mkdir()
        manifest = {"identity": {"suite": suite, "seed": 7, "task_ids": list(tasks),
                                 "init_indices": list(inits), "checkpoint": "../checkpoint",
                                 "oft_revision": "oft-commit", "libero_revision": "libero-commit"},
                    "texture_perturbation": False, "environment_seed": 0, "tensorflow_gpu_disabled": True,
                    "checkpoint_config_sha256_before_loading": "config-hash", "checkpoint_files": [],
                    "oft_source": "../oft", "libero_source": "../libero", "model_loaded": True,
                    "config": {"seed": 7, "center_crop": True, "num_trials_per_task": len(inits)}}
        (worker / "manifest.json").write_text(json.dumps(manifest))
        records = []
        for task in tasks:
            for init in inits:
                status = "error" if (task, init) == error else "success"
                video = worker / f"{task}_{init}.mp4"
                video.write_bytes(b"placeholder")
                records.append({"task_id": task, "init_index": init, "status": status, "success": status == "success",
                                "task_name": f"task{task}", "bddl_sha256": f"hash{task}", "seed": 7,
                                "environment_seed": 0, "errors": ["simulation error"] if status == "error" else [],
                                "video": video.name})
        (worker / "episodes.jsonl").write_text("".join(json.dumps(row) + "\n" for row in records))
        return worker

    def test_complete_exact_grid_and_relative_video_links(self):
        workers = [self.worker("a", range(5)), self.worker("b", range(5, 10))]
        output = self.root / "results"
        report = summary.collect(workers, output)
        self.assertEqual(report["status"], "complete")
        self.assertEqual(report["total"]["successes"], 50)
        self.assertEqual(report["episodes"][0]["video"], "../a/0_0.mp4")
        summary.write_outputs(report, output)
        self.assertIn("../a/0_0.mp4", (output / "report.md").read_text())
        self.assertEqual(len((output / "per_task.csv").read_text().splitlines()), 11)

    def test_partial_run_is_not_complete(self):
        report = summary.collect([self.worker("one", [0], [0])], self.root / "results")
        self.assertEqual(report["status"], "incomplete")
        self.assertEqual(report["total"]["missing"], 49)

    def test_duplicate_and_unexpected_episodes_rejected(self):
        workers = [self.worker("a", [0]), self.worker("b", [0])]
        with self.assertRaisesRegex(ValueError, "Duplicate episode"):
            summary.collect(workers, self.root / "results")
        with self.assertRaisesRegex(ValueError, "Unexpected"):
            summary.collect([self.worker("extra", [10])], self.root / "results")

    def test_configuration_model_and_revision_conflicts_rejected(self):
        a = self.worker("a", [0])
        b = self.worker("b", [1])
        manifest_path = b / "manifest.json"
        original = json.loads(manifest_path.read_text())
        for field, value in (("checkpoint", "../different-model"), ("oft_revision", "different-commit")):
            data = json.loads(json.dumps(original))
            data["identity"][field] = value
            manifest_path.write_text(json.dumps(data))
            with self.assertRaisesRegex(ValueError, "mismatch"):
                summary.collect([a, b], self.root / "results")
        data = json.loads(json.dumps(original))
        data["config"]["center_crop"] = False
        manifest_path.write_text(json.dumps(data))
        with self.assertRaisesRegex(ValueError, "configuration mismatch"):
            summary.collect([a, b], self.root / "results")

    def test_runtime_errors_not_hidden_as_failures(self):
        worker = self.worker("all", range(10), error=(0, 0))
        report = summary.collect([worker], self.root / "results")
        self.assertEqual(report["status"], "completed_with_errors")
        self.assertEqual(report["total"]["errors"], 1)
        self.assertEqual(report["total"]["task_failures"], 0)
        self.assertEqual(report["total"]["success_rate_all_attempted"], 49 / 50)
        records = [json.loads(line) for line in (worker / "episodes.jsonl").read_text().splitlines()]
        records[0]["status"] = "failure"
        (worker / "episodes.jsonl").write_text("".join(json.dumps(row) + "\n" for row in records))
        with self.assertRaisesRegex(ValueError, "Runtime error hidden"):
            summary.collect([worker], self.root / "results")

    def test_cli_rejection_writes_an_explicit_invalid_report(self):
        worker = self.worker("one", [0])
        output = self.root / "results"
        result = summary.main(["--workers", str(worker), str(worker), "--output", str(output)])
        self.assertEqual(result, 1)
        self.assertEqual(json.loads((output / "summary.json").read_text())["status"], "invalid")
        self.assertEqual(len((output / "per_task.csv").read_text().splitlines()), 1)

    def test_four_suites_with_one_task_and_two_nonconsecutive_states(self):
        for suite in ("libero_spatial", "libero_object", "libero_goal", "libero_10"):
            with self.subTest(suite=suite), contextlib.redirect_stdout(io.StringIO()):
                worker = self.worker(suite, [2], [0, 49], suite=suite)
                output = self.root / f"{suite}_report"
                result = summary.main(["--workers", str(worker), "--output", str(output),
                                       "--task-ids", "2", "--init-indices", "0,49"])
                self.assertEqual(result, 0)
                report = json.loads((output / "summary.json").read_text())
                self.assertEqual(report["total"]["expected"], 2)
                self.assertEqual(report["configuration"]["suite"], suite)
                self.assertEqual(report["init_indices"], [0, 49])
                self.assertIn("2/2", (output / "report.md").read_text())
                self.assertNotIn("50 回合", (output / "report.md").read_text())

    def test_cannot_mix_suites_or_paired_results(self):
        first = self.worker("one", [0])
        second = self.worker("two", [1], suite="libero_object")
        with self.assertRaisesRegex(ValueError, "mismatch"):
            summary.collect([first, second], self.root / "results")
        manifest = first / "manifest.json"
        data = json.loads(manifest.read_text())
        data["identity"]["evaluation_mode"] = "fixed_texture_pair"
        manifest.write_text(json.dumps(data))
        with self.assertRaisesRegex(ValueError, "normal OFT"):
            summary.collect([first], self.root / "results")

    def test_rejects_overwriting_archives_and_workers(self):
        worker = self.worker("one", [0])
        summary_path = worker / "summary.json"
        summary_path.write_text("original")
        for output in (worker, worker / "new", summary.PROJECT_ROOT / "data/raw/oft/summary"):
            with self.subTest(output=output), contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                summary.main(["--workers", str(worker), "--output", str(output)])
        self.assertEqual(summary_path.read_text(), "original")
        self.assertFalse((worker / "new").exists())


if __name__ == "__main__":
    unittest.main()
