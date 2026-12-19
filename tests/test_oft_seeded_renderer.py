"""Native seed integrity checks for OpenVLA-to-OFT transfer."""

import unittest

import numpy as np

from scripts.oft_seeded_renderer import validate_seed


class OFTSeededRendererTests(unittest.TestCase):
    def test_accepts_exact_native_seed_within_global_budget(self):
        original = np.zeros((2, 2, 3), dtype=np.uint8)
        seed = original.copy()
        seed[0, 0] = 128
        self.assertEqual(validate_seed(seed, original, 128 / 255), 128)

    def test_rejects_invalid_or_out_of_budget_seed(self):
        original = np.zeros((2, 2, 3), dtype=np.uint8)
        seed = original.copy()
        seed[0, 0, 0] = 129
        with self.assertRaisesRegex(ValueError, "budget"):
            validate_seed(seed, original, 128 / 255)
        with self.assertRaisesRegex(ValueError, "matching native RGB"):
            validate_seed(seed.astype(np.float32), original, 1)


if __name__ == "__main__":
    unittest.main()
