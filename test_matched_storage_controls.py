import unittest

import numpy as np

from frozen_noise_audit import SUBJECTS as PRIOR_SUBJECTS, WORDS as PRIOR_PAIRS
from matched_storage_controls import CONTEXTS, PAIRS, SUBJECTS, crossed_boot, design_bases, summarize_ratio


class MatchedControlTests(unittest.TestCase):
    def test_untouched_grid_and_distinct_pool(self):
        self.assertEqual(len(SUBJECTS) * len(PAIRS), 32)
        self.assertFalse(set(SUBJECTS) & set(PRIOR_SUBJECTS))
        self.assertFalse({v for p in PAIRS for v in p} & {v for p in PRIOR_PAIRS for v in p})
        self.assertFalse(set(CONTEXTS) & set(SUBJECTS))

    def test_norm_matching_handles_zero_and_matches_exactly(self):
        z = np.array([0., 0.], dtype=np.float32)
        l = np.array([3., 0.], dtype=np.float32)
        d = np.array([[0., 0.], [0., 1.], [0., 2.]], dtype=np.float32)
        v, idx = design_bases(z, l, d[1], d)
        self.assertEqual(idx, 2)
        self.assertAlmostEqual(float(np.linalg.norm(v[3]-z)), float(np.linalg.norm(l-z)))
        np.testing.assert_array_equal(v[3], [0., 3.])
        with self.assertRaises(ValueError):
            design_bases(z, z, d[1], d)

    def test_crossed_resampling_retains_pairings(self):
        base = np.arange(32).reshape(4, 8)
        grid = np.stack([base, base + 23], axis=-1)
        out = crossed_boot(grid)
        self.assertEqual(out.shape, (4000, 4, 8, 2))
        self.assertTrue(np.all(out[..., 1] - out[..., 0] == 23))

    def test_ratio_screen_uses_both_ends_of_interval(self):
        grid = np.broadcast_to([0., 1., 1.5, .6, 1.], (4, 8, 5))
        a = summarize_ratio(grid, crossed_boot(grid))
        self.assertTrue(a["ordinary_context"]["within_screen"])
        self.assertFalse(a["identity"]["within_screen"])
        self.assertFalse(a["nearest_context"]["within_screen"])
        self.assertFalse(a["scaled_context"]["within_screen"])


if __name__ == "__main__":
    unittest.main()
