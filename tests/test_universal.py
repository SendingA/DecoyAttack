"""Regression and integrity tests for the fixed-texture and original-scene panels."""

import csv
import tempfile
import unittest
from pathlib import Path

from vladecoy import universal as u


class UniversalTests(unittest.TestCase):
    def test_paired_asr_and_recoveries(self):
        rows = [{"clean_success": clean, "success": candidate}
                for clean, candidate in [(1, 0), (1, 1), (0, 1), (0, 0), (0, 0)]]
        metrics = u._metrics(rows)
        self.assertEqual(metrics["success_rate"], 2 / 5)
        self.assertEqual(metrics["conditional_asr"], 1 / 2)
        self.assertEqual(metrics["recovery_rate"], 1 / 3)
        self.assertIsNone(u._metrics(rows[2:])["conditional_asr"])
        self.assertIsNone(u._metrics(rows[:2])["recovery_rate"])
        self.assertNotIn("conditional_asr", u._metrics([dict(success=1, clean_success=None)]))

    def test_rejects_changed_physics(self):
        clean = dict(suite="long", task_id=3, state_id=2, success=1, summary_path="summary.json",
                     **{h: "a" * 64 for h in u.HASHES})
        for field in u.HASHES:
            with self.subTest(field), self.assertRaisesRegex(ValueError, "physics differ"):
                u._pair(clean, dict(clean, **{field: "b" * 64}), "universal")

    def test_rejects_duplicate_or_missing_states(self):
        rows = [dict(task_id=2, state_id=i) for i in range(50)]
        u._coverage(rows, 2)
        for partial in (rows[:-1], rows[:-1] + rows[:1]):
            with self.assertRaises(ValueError):
                u._coverage(partial, 2)

    def test_only_known_summary_path_bases_are_accepted(self):
        self.assertEqual(u._summary_path("../../runs/a/summary.json"), "DecoyAttack/runs/a/summary.json")
        self.assertEqual(u._summary_path("archive/tex3d_runtime/runs/a/summary.json"),
                         "tex3d_runtime/runs/a/summary.json")
        for path in ("/runs/a/summary.json", "../tex3d_runtime/../summary.json", "runs/a/log.json"):
            with self.subTest(path), self.assertRaises(ValueError):
                u._summary_path(path)

    def test_long_transfer_scopes(self):
        c = next(c for c in u.CAMPAIGNS if c.suite == "long" and c.source == 3)
        rows = [dict(suite=c.suite, condition=c.condition, task_id=task, state_id=state, clean_success=1, success=0)
                for task in range(10) for state in range(50)]
        panels = {(r["scope"], r["panel"]): r["episodes"] for r in u._panels(rows, c)}
        self.assertEqual(panels["transfer", "all"], 450)
        self.assertEqual(panels["truly_unadapted", "all"], 400)
        self.assertEqual(panels["truly_unadapted", "heldout"], 320)
        self.assertEqual(panels["source", "train"], 10)

    def test_archived_panels(self):
        raw = Path(__file__).resolve().parents[1] / "data/raw"
        with tempfile.TemporaryDirectory() as tmp:
            report = u.build(raw, Path(tmp))
            self.assertEqual(report["verified_shards"], 650)
            with (Path(tmp) / "episodes.csv").open(newline="") as f:
                records = list(csv.DictReader(f))
            with (Path(tmp) / "panels.csv").open(newline="") as f:
                panels = list(csv.DictReader(f))
        self.assertEqual(len(records), 4500)
        self.assertEqual(len({(r["suite"], r["task_id"], r["state_id"], r["condition"]) for r in records}), 4500)
        self.assertEqual(len(panels), 72)
        totals = [r for r in panels if r["scope"] == r["panel"] == "all"]
        original = [r for r in totals if r["condition"] == "without_decoy"]
        self.assertEqual(sum(int(r["successes"]) for r in original), 1337)
        self.assertTrue(all(r["conditional_asr"] == "" for r in original))
        actual = {(r["suite"], r["condition"]): (int(r["successes"]), int(r["induced_failures"]),
                                                  int(r["clean_successes"]))
                  for r in totals if r["condition"] != "without_decoy"}
        self.assertEqual(actual, {
            ("spatial", "universal"): (13, 355, 367),
            ("object", "universal"): (25, 292, 309),
            ("goal", "universal"): (2, 377, 379),
            ("long", "universal"): (212, 119, 255),
            ("long", "universal_1000"): (237, 108, 255),
        })
