"""Suite contracts for normal OFT inference, without third-party imports."""

from pathlib import Path
import re
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from vladecoy.oft.suites import SUITES, get_suite, normalize_suite


class SuiteTests(unittest.TestCase):
    def test_aliases_and_canonical_names(self):
        for alias, expected in (("spatial", "libero_spatial"), ("object", "libero_object"),
                                ("goal", "libero_goal"), ("long", "libero_10"),
                                ("10", "libero_10"), ("LIBERO-LONG", "libero_10")):
            with self.subTest(alias=alias):
                self.assertEqual(normalize_suite(alias), expected)
                self.assertEqual(normalize_suite(expected), expected)
        for invalid in ("", "libero_90", "all", None):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                normalize_suite(invalid)

    def test_unique_pinned_checkpoints_and_upstream_limits(self):
        self.assertEqual(len(SUITES), 4)
        self.assertEqual(len({c["repository"] for c in SUITES.values()}), 4)
        limits = {"libero_spatial": 220, "libero_object": 280, "libero_goal": 300, "libero_10": 520}
        for name, config in SUITES.items():
            with self.subTest(suite=name):
                self.assertEqual(config["suite"], name)
                self.assertEqual(config["max_steps"], limits[name])
                self.assertTrue(re.fullmatch(r"[0-9a-f]{40}", config["revision"]))
                self.assertEqual(Path(config["checkpoint_dir"]).parent, Path("assets/models"))
                self.assertEqual(config["checkpoint_dir"].split("/")[-1], config["repository"].split("/")[-1])
                self.assertEqual((config["task_count"], config["action_chunk_size"], config["action_dim"]), (10, 8, 7))

    def test_goal_uses_distinct_training_step_and_results_are_copies(self):
        goal = get_suite("goal")
        self.assertEqual(goal["action_head_filename"], "action_head--50000_checkpoint.pt")
        self.assertEqual(goal["proprio_projector_filename"], "proprio_projector--50000_checkpoint.pt")
        goal["max_steps"] = 1
        self.assertEqual(get_suite("goal")["max_steps"], 300)
        for name in ("spatial", "object", "long"):
            self.assertEqual(get_suite(name)["action_head_filename"], "action_head--150000_checkpoint.pt")


if __name__ == "__main__":
    unittest.main()
