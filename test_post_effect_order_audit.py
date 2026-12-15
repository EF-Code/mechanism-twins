import unittest

import numpy as np

from order_margin_audit import screen
from post_effect_order_audit import stored_effects


class FinalEffectCastTests(unittest.TestCase):
    def test_all_finite_half_bin_boundaries_are_monotone(self):
        values = np.arange(65536, dtype=np.uint16).view(np.float16).astype(np.float64)
        unique = np.unique(values[np.isfinite(values)])
        boundaries = (unique[:-1] + unique[1:]) / 2
        source = np.sort(np.concatenate((unique, boundaries, np.nextafter(boundaries, np.inf),
                                        np.nextafter(boundaries, -np.inf))))
        rounded = stored_effects(source)
        self.assertTrue(np.all(rounded[1:] >= rounded[:-1]))

    def test_signed_zero_collision_replays_both_endpoints(self):
        values = np.array([[-1e-12], [1e-12], [1e-6]])
        observed = screen(values, stored_effects(values), 0.0)
        self.assertEqual(observed["accepted"], 2)
        self.assertEqual(observed["wrong"], 0)
        self.assertEqual(observed["replay_slots"], 2)

    def test_non_finite_or_overflowing_cache_is_rejected(self):
        for invalid in (float("nan"), float("inf"), -1e10):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                stored_effects([1, invalid])
