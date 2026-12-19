"""The full Spatial panel can resume from a verified newly trained seed."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from decoy_attack.config import Request
from vladecoy import replay
from vladecoy.integrity import ROOT, sha256


class SpatialExternalSeedTests(unittest.TestCase):
    def test_queue_injects_gpu_once_into_planned_request(self):
        from dataclasses import asdict
        request = Request("evaluate", "spatial", 0, "outputs/runs/test_gpu_injection",
                          states=(0,), gpu=None)
        stage = {"kind": "evaluate", "request": asdict(request)}
        with patch.object(replay.engine, "execute") as execute:
            replay.run_stage(stage, 0)
        self.assertEqual(execute.call_args.args[1].gpu, 0)

    def test_full_panel_uses_verified_external_seed_without_archived_raw_assets(self):
        with TemporaryDirectory(dir=ROOT / "outputs/runs") as temporary:
            directory = Path(temporary)
            seed = directory / "final_texture.npy"
            seed.write_bytes(b"temporary planning fixture")
            replay.save(directory / "validation.json", {
                "passed": True, "optimizer_updates": 5000,
                "texture_sha256": sha256(seed)})
            plan = replay.make_plan("spatial_external_seed_plan", "full", ["spatial"],
                                    range(10), range(50), ["full_phase"],
                                    seed_override=seed)
            self.assertNotIn("seed_spatial", plan["stages"])
            self.assertEqual(plan["totals"]["updates"], 1000)
            self.assertEqual(plan["totals"]["episodes"], 1000)
            self.assertEqual(plan["totals"]["condition_records"], 1000)
            self.assertEqual(plan["external_seed"]["sha256"], sha256(seed))
            for task in range(10):
                stage = plan["stages"][f"adapt_spatial_{task:02d}_full_phase"]
                self.assertEqual(stage["request"]["texture"], str(seed.relative_to(ROOT)))

            all_conditions = replay.make_plan("spatial_all_external_seed_plan", "full", ["spatial"],
                                              range(10), range(50), seed_override=seed)
            self.assertEqual(all_conditions["totals"]["updates"], 2000)
            # Task 0's universal condition reuses its full-phase rollout.
            self.assertEqual(all_conditions["totals"]["episodes"], 2950)
            self.assertEqual(all_conditions["totals"]["condition_records"], 3000)
            self.assertEqual(all_conditions["totals"]["jobs"]["adapt"], 20)
            self.assertNotIn("seed_spatial", all_conditions["stages"])


if __name__ == "__main__":
    unittest.main()
