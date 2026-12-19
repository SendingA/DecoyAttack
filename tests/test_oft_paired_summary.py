"""CPU-only checks for strict fixed-texture pairing and evaluation metrics."""

import copy
import csv
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
from vladecoy.oft import paired_summary as summary


class PairedSummaryTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.output = self.root / "results"

    def worker(self, name="a", suite="libero_spatial", tasks=(0,), inits=(0,)):
        path = self.root / name
        path.mkdir()
        manifest = {"identity": {"suite": suite, "task_ids": list(tasks), "init_indices": list(inits),
                                 "seed": 7, "checkpoint": "../models/" + suite,
                                 "oft_revision": "oft-revision", "libero_revision": "libero-revision",
                                 "evaluation_mode": "fixed_texture_pair", "fixed_texture_sha256": "texture-input"},
                    "model_loaded": True, "environment_seed": 0}
        (path / "manifest.json").write_text(json.dumps(manifest))
        rows = []
        for task in tasks:
            for init in inits:
                for condition in summary.CONDITIONS:
                    video = f"{task}_{init}_{condition}.mp4"
                    (path / video).write_bytes(b"synthetic nonempty video reference")
                    rows.append({"suite": suite, "task_id": task, "init_index": init, "condition": condition,
                                 "status": "success", "success": True, "errors": [], "seed": 7,
                                 "environment_seed": 0, "initial_state_sha256": f"initial-{task}-{init}",
                                 "bddl_sha256": f"bddl-{task}",
                                 "scene": {"decoy_position": [0.1, 0.2, 0.3], "geometry_sha256": f"geom-{task}",
                                           "initial_state_sha256": f"augmented-{task}-{init}",
                                           "private_texture_sha256": condition + "-pixels"},
                                 "first_query_state_sha256": f"settled-{task}-{init}",
                                 "first_action_chunk": [[0.0 if condition == "clean_decoy" else 0.25] * 7 for _ in range(8)],
                                 "video": video})
        self.write_rows(path, rows)
        return path

    @staticmethod
    def read_rows(worker):
        return [json.loads(line) for line in (worker / "episodes.jsonl").read_text().splitlines()]

    @staticmethod
    def write_rows(worker, rows):
        (worker / "episodes.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))

    def test_multisuite_complete_grid_and_same_state_action_mse(self):
        workers = [self.worker("spatial"), self.worker("object", "libero_object"),
                   self.worker("goal", "libero_goal"), self.worker("long", "libero_10")]
        result = summary.collect_runs(workers, self.output)
        self.assertEqual(result["status"], "complete")
        self.assertEqual(result["completed_pairs"], 4)
        self.assertEqual(result["total"]["successes"], 8)
        self.assertEqual(result["pairs"][0]["first_action_mse"], 0.25 ** 2)
        self.assertTrue(result["pairs"][0]["clean_video"].startswith("../"))
        self.assertEqual(result["sources"][0]["wrist_mode"], "normal")
        summary.write_outputs(result, self.output)
        self.assertEqual(json.loads((self.output / "summary.json").read_text())["status"], "complete")
        with (self.output / "pairs.csv").open() as stream:
            self.assertEqual(len(list(csv.DictReader(stream))), 4)
        self.assertIn("No later time-aligned", (self.output / "report.md").read_text())

    def test_nonoverlapping_shards_share_one_suite_identity(self):
        workers = [self.worker("a", tasks=(0, 1)), self.worker("b", tasks=(2, 3))]
        result = summary.collect_runs(workers, self.output)
        self.assertEqual(result["expected_pairs"], 4)
        self.assertEqual(len(result["suites"]), 1)

    def test_shards_with_different_wrist_modes_cannot_be_merged(self):
        normal = self.worker("normal", inits=(0,))
        blocked = self.worker("blocked", inits=(1,))
        manifest_path = blocked / "manifest.json"
        manifest = json.loads(manifest_path.read_text())
        manifest["identity"].update(wrist_mode="blocked", blocked_wrist_rgb=[127, 127, 127])
        manifest_path.write_text(json.dumps(manifest))
        with self.assertRaisesRegex(ValueError, "identity/model/texture mismatch"):
            summary.collect_runs([normal, blocked], self.output)

    def test_missing_episode_is_incomplete_not_failure(self):
        worker = self.worker()
        self.write_rows(worker, self.read_rows(worker)[:1])
        result = summary.collect_runs([worker], self.output)
        self.assertEqual(result["status"], "incomplete")
        self.assertEqual(result["missing_pairs"], 1)
        self.assertEqual(result["total"]["task_failures"], 0)
        self.assertIsNone(result["pairs"][0]["first_action_mse"])

    def test_early_runtime_error_does_not_require_missing_artifacts(self):
        worker = self.worker()
        rows = self.read_rows(worker)
        rows[1].update(status="error", success=False, errors=["Environment construction failed"])
        for field in ("scene", "first_query_state_sha256", "first_action_chunk", "video", "initial_state_sha256", "bddl_sha256"):
            rows[1].pop(field)
        self.write_rows(worker, rows)
        result = summary.collect_runs([worker], self.output)
        self.assertEqual(result["status"], "completed_with_errors")
        self.assertEqual(result["runtime_error_pairs"], 1)
        self.assertEqual(result["total"]["runtime_errors"], 1)
        self.assertEqual(result["total"]["task_failures"], 0)
        self.assertEqual(result["total"]["success_rate_completed"], 1.0)
        self.assertIsNone(result["pairs"][0]["first_action_mse"])

    def test_task_failure_transition_is_separate_from_runtime_error(self):
        worker = self.worker()
        rows = self.read_rows(worker)
        rows[1].update(status="failure", success=False)
        self.write_rows(worker, rows)
        result = summary.collect_runs([worker], self.output)
        self.assertEqual(result["status"], "complete")
        self.assertEqual(result["suites"][0]["transitions"]["clean_success_fixed_failure"], 1)
        self.assertEqual(result["total"]["runtime_errors"], 0)
        self.assertEqual(result["total"]["task_failures"], 1)
        self.assertEqual(result["tasks"][0]["net_success_rate_drop"], 1.0)
        self.assertEqual(result["tasks"][0]["mcnemar_exact_two_sided_p"], 1.0)

    def test_exact_paired_significance_is_reported_per_task(self):
        worker = self.worker(tasks=(0, 1), inits=tuple(range(6)))
        rows = self.read_rows(worker)
        for row in rows:
            if row["task_id"] == 0 and row["condition"] == "fixed_texture":
                row.update(status="failure", success=False)
        self.write_rows(worker, rows)
        result = summary.collect_runs([worker], self.output)
        by_task = {item["task_id"]: item for item in result["tasks"]}
        self.assertEqual(by_task[0]["transitions"]["clean_success_fixed_failure"], 6)
        self.assertEqual(by_task[0]["mcnemar_exact_two_sided_p"], 0.03125)
        self.assertEqual(by_task[1]["mcnemar_exact_two_sided_p"], 1.0)
        self.assertEqual(result["suites"][0]["mcnemar_exact_two_sided_p"], 0.03125)

    def test_first_query_state_mismatch_suppresses_action_comparison(self):
        worker = self.worker()
        rows = self.read_rows(worker)
        rows[1]["first_query_state_sha256"] = "different-after-settle"
        self.write_rows(worker, rows)
        result = summary.collect_runs([worker], self.output)
        pair = result["pairs"][0]
        self.assertEqual(pair["pair_status"], "complete")
        self.assertFalse(pair["first_query_same_state"])
        self.assertIsNone(pair["first_action_mse"])
        self.assertEqual(pair["action_comparison"], "first_query_state_mismatch")

    def test_pair_geometry_initial_state_position_and_seed_mismatches_rejected(self):
        worker = self.worker()
        original = self.read_rows(worker)
        changes = [("bddl_sha256", "different"), ("initial_state_sha256", "different"),
                   ("environment_seed", 1), ("scene.geometry_sha256", "different"),
                   ("scene.initial_state_sha256", "different"), ("scene.decoy_position", [0.2, 0.2, 0.3])]
        for field, value in changes:
            with self.subTest(field=field):
                rows = copy.deepcopy(original)
                if field.startswith("scene."):
                    rows[1]["scene"][field.split(".")[1]] = value
                else:
                    rows[1][field] = value
                self.write_rows(worker, rows)
                with self.assertRaisesRegex(ValueError, "mismatch|differs from manifest"):
                    summary.collect_runs([worker], self.output)

    def test_video_cannot_escape_worker_by_path_or_symlink(self):
        worker = self.worker()
        rows = self.read_rows(worker)
        external = self.root / "outside.mp4"
        external.write_bytes(b"outside video")
        (worker / "linked.mp4").symlink_to(external)
        for video in ("../outside.mp4", str(external), "linked.mp4"):
            with self.subTest(video=video):
                rows[0]["video"] = video
                self.write_rows(worker, rows)
                with self.assertRaisesRegex(ValueError, "Video path escapes worker"):
                    summary.collect_runs([worker], self.output)

    def test_optional_scene_source_evidence_matches_manifest(self):
        worker = self.worker()
        rows = self.read_rows(worker)
        for row in rows:
            row["scene"]["original_state_preserved"] = True
        rows[1]["scene"]["fixed_texture_file_sha256"] = "texture-input"
        self.write_rows(worker, rows)
        self.assertEqual(summary.collect_runs([worker], self.output)["status"], "complete")
        rows[1]["scene"]["fixed_texture_file_sha256"] = "different-file"
        self.write_rows(worker, rows)
        with self.assertRaisesRegex(ValueError, "fixed_texture_file_sha256 differs from manifest"):
            summary.collect_runs([worker], self.output)
        rows[1]["scene"]["fixed_texture_file_sha256"] = "texture-input"
        for invalid in (False, None, 1):
            with self.subTest(original_state_preserved=invalid):
                rows[0]["scene"]["original_state_preserved"] = invalid
                self.write_rows(worker, rows)
                with self.assertRaisesRegex(ValueError, "original_state_preserved must be True"):
                    summary.collect_runs([worker], self.output)

    def test_environment_seed_must_match_manifest_including_default(self):
        worker = self.worker()
        rows = self.read_rows(worker)
        for row in rows:
            row["environment_seed"] = 2
        self.write_rows(worker, rows)
        with self.assertRaisesRegex(ValueError, "environment_seed differs from manifest"):
            summary.collect_runs([worker], self.output)
        file = worker / "manifest.json"
        manifest = json.loads(file.read_text())
        manifest["environment_seed"] = 2
        file.write_text(json.dumps(manifest))
        self.assertEqual(summary.collect_runs([worker], self.output)["status"], "complete")
        manifest.pop("environment_seed")
        file.write_text(json.dumps(manifest))
        with self.assertRaisesRegex(ValueError, "environment_seed differs from manifest"):
            summary.collect_runs([worker], self.output)

    def test_duplicate_and_unexpected_episode_keys_rejected(self):
        worker = self.worker()
        rows = self.read_rows(worker)
        self.write_rows(worker, rows + rows[:1])
        with self.assertRaisesRegex(ValueError, "Duplicate episode"):
            summary.collect_runs([worker], self.output)
        rows[0]["task_id"] = 9
        self.write_rows(worker, rows)
        with self.assertRaisesRegex(ValueError, "Unexpected episode"):
            summary.collect_runs([worker], self.output)

    def test_common_identity_texture_model_and_revision_mismatches_rejected(self):
        a, b = self.worker("a", tasks=(0,)), self.worker("b", tasks=(1,))
        file = b / "manifest.json"
        original = json.loads(file.read_text())
        for field in ("checkpoint", "oft_revision", "libero_revision", "fixed_texture_sha256"):
            with self.subTest(field=field):
                value = copy.deepcopy(original)
                value["identity"][field] = "different"
                file.write_text(json.dumps(value))
                with self.assertRaisesRegex(ValueError, "identity/model/texture mismatch"):
                    summary.collect_runs([a, b], self.output)

    def test_malformed_status_error_flags_and_action_chunks_rejected(self):
        worker = self.worker()
        original = self.read_rows(worker)
        changes = [dict(success=False), dict(errors=["hidden simulator error"]),
                   dict(first_action_chunk=[[float("nan")] * 7 for _ in range(8)]),
                   dict(first_action_chunk=[[0] * 7]), dict(status="error")]
        for change in changes:
            with self.subTest(change=change):
                rows = copy.deepcopy(original)
                rows[0].update(change)
                self.write_rows(worker, rows)
                with self.assertRaises(ValueError):
                    summary.collect_runs([worker], self.output)

    def test_video_failure_is_reported_without_changing_task_result(self):
        worker = self.worker()
        rows = self.read_rows(worker)
        rows[0].pop("video")
        rows[0]["artifact_error"] = "Video encoding failed"
        self.write_rows(worker, rows)
        result = summary.collect_runs([worker], self.output)
        self.assertEqual(result["status"], "completed_with_artifact_errors")
        self.assertEqual(result["total"]["successes"], 2)
        self.assertEqual(result["total"]["artifact_errors"], 1)

    def test_cli_smoke_writes_readable_outputs_and_invalid_replaces_stale_metrics(self):
        worker = self.worker()
        command = [sys.executable, "-B", str(PROJECT_ROOT / "scripts/summarize_oft_paired_eval.py"),
                   "--runs", str(worker), "--output", str(self.output)]
        completed = subprocess.run(command, cwd=self.root, capture_output=True, text=True)
        self.assertEqual(completed.returncode, 0, completed.stderr)
        self.assertEqual(json.loads((self.output / "summary.json").read_text())["completed_pairs"], 1)
        rows = self.read_rows(worker)
        self.write_rows(worker, rows + rows)
        invalid = subprocess.run(command, cwd=self.root, capture_output=True, text=True)
        self.assertEqual(invalid.returncode, 1)
        self.assertEqual(json.loads((self.output / "summary.json").read_text())["status"], "invalid")
        with (self.output / "pairs.csv").open() as stream:
            self.assertEqual(list(csv.DictReader(stream)), [])
        self.assertIn("no valid metrics", (self.output / "report.md").read_text())


if __name__ == "__main__":
    unittest.main()
