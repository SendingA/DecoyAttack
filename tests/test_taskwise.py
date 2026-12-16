"""Regression and negative coverage for historical native evaluation parsing."""
import csv
import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from vladecoy import taskwise as tw

RAW = Path(__file__).resolve().parents[1] / "data/raw"


class TaskwiseTests(unittest.TestCase):
    def test_asr_is_conditional(self):
        metrics = tw._metric([{"clean_success": c, "success": s}
                              for c, s in [(0, 0), (1, 0), (1, 1), (0, 1), (0, 0)]])
        self.assertEqual(metrics["success_rate"], 2 / 5)
        self.assertEqual(metrics["conditional_ASR_rate"], 1 / 2)
        self.assertEqual(metrics["recovery_n"], 1)
        self.assertIsNone(tw._metric([{"clean_success": 0, "success": 1}])["conditional_ASR_rate"])

    def test_path_bases(self):
        expected = "tex3d_runtime/runs/demo/summary.json"
        self.assertEqual(tw._path("spatial", "../demo/summary.json"), expected)
        self.assertEqual(tw._path("object_seed", "archive/" + expected), expected)
        with self.assertRaises(ValueError):
            tw._path("goal", "../../runs/../../../other/summary.json")

    def test_corruption_and_truncation_are_rejected(self):
        sample = RAW / "tex3d_runtime/runs/added_decoy_full50_clean00_retry_20261019_01/summary.json"
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            tw._shard(sample, "0" * 64)
        doc = json.loads(sample.read_bytes())
        doc["episodes"][0]["complete"] = False
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "summary.json"
            data = json.dumps(doc).encode()
            path.write_bytes(data)
            with self.assertRaises(ValueError):
                tw._shard(path, hashlib.sha256(data).hexdigest())

    def test_replay_archive(self):
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder)
            result = tw.build(RAW, output)
            self.assertEqual((result["episodes"], result["verified_summaries"]), (9500, 950))
            self.assertEqual(result["historical_panels_checked"], 667)
            with (output / "metrics.csv").open(newline="") as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(len(rows), 627)
            long_heldout = {r["condition"]: int(r["conditional_ASR_n"]) for r in rows
                            if (r["suite"], r["task_id"], r["split"]) == ("long", "all", "heldout")}
            self.assertEqual(long_heldout, {"clean_decoy": 0, "full_phase": 121,
                                            "refresh": 122, "full_phase_1000": 128})
