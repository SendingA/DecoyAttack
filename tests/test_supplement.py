"""Preserve stopped and incomplete secondary runs during CPU replay."""
import csv
import json
import tempfile
import unittest
from pathlib import Path

from vladecoy import supplement

RAW = Path(__file__).resolve().parents[1] / "data/raw"


class SupplementTests(unittest.TestCase):
    def test_incomplete_panel(self):
        row = supplement._panel("test", "long", 0, "", "all", "test", {0: False}, 50, {0: True})
        self.assertEqual(row["observed"], 1)
        self.assertIsNone(row["successes"])
        self.assertIsNone(row["conditional_failure_rate"])

    def test_pairing_keys(self):
        with self.assertRaises(ValueError):
            supplement._panel("test", "long", 0, "", "all", "test", {0: False}, 1, {1: True})

    def test_snapshot(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            result = supplement.build(RAW, output)
            self.assertEqual(result, json.loads((output / "coverage.json").read_bytes()))
            self.assertEqual(result["campaigns"]["followup"]["status"], "stopped")
            self.assertEqual(result["campaigns"]["visibility"]["episodes"], 1650)
            self.assertEqual(result["campaigns"]["earlier_goal"]["accepted_eval_jobs"], 0)
            with (output / "metrics.csv").open(newline="") as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(len(rows), 327)
            self.assertTrue(all(not r["successes"] for r in rows if r["status"] == "incomplete"))
            counts = {r["position"]: int(r["success_to_failure"]) for r in rows
                      if r["experiment"] == "object_position" and r["condition"] == "full_phase"
                      and r["task_id"] == "all"}
            self.assertEqual(counts, {"P0": 55, "P1": 23, "P2": 18, "P3": 14, "P4": 16})
            with (output / "offset.csv").open(newline="") as stream:
                self.assertEqual(len(list(csv.DictReader(stream))), 12)
