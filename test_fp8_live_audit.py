import unittest

import numpy as np

from fp8_live_audit import FORMATS, absmax_scale, fp8_effect, screen_signs_and_orders, store_fp8


class Scorer:
    def readout(self, activation, pos, words):
        return float(activation.sum())


class FP8StorageTests(unittest.TestCase):
    def test_exact_values_and_zero(self):
        values = np.array([-1., -.5, 0., .5, 1.], dtype=np.float32)
        for dtype in FORMATS.values():
            np.testing.assert_array_equal(store_fp8(values, dtype, np.float32(1.0)), values)
            self.assertEqual(absmax_scale(np.float32(0), dtype), 1.0)

    def test_raw_overflow_rejected(self):
        for dtype in FORMATS.values():
            with self.assertRaisesRegex(ValueError, "exceeds FP8 range"):
                store_fp8(np.array([1e8], dtype=np.float32), dtype, np.float32(1.0))

    def test_scaled_rows_stay_finite_and_preserve_peaks(self):
        a = np.array([[0., 0.], [12., -6.], [-1e-5, 5e-6]], dtype=np.float32)
        for dtype in FORMATS.values():
            scale = absmax_scale(np.max(np.abs(a), axis=1, keepdims=True), dtype)
            q = store_fp8(a, dtype, scale)
            self.assertTrue(np.all(np.isfinite(q)))
            np.testing.assert_allclose(np.max(np.abs(q), axis=1), np.max(np.abs(a), axis=1))

    def test_same_donor_is_exact_identity(self):
        a = np.arange(22, dtype=np.float32).reshape(11, 2) / np.float32(13)
        for dtype in FORMATS.values():
            for scaled in (False, True):
                self.assertEqual(fp8_effect(Scorer(), a, a[4], (), dtype, scaled), 0.)

    def test_screen_records_unresolved_cases_and_missed_bound(self):
        prior = {"metrics_vs_fp32": {"fp16": {"rms": .001}, "e4": {"rms": .01,
                                                                "max_absolute": .1}}}
        evaluation = {"effects": {"fp32": [[.2, .02], [-.05, .02]],
                                  "e4": [[.4, -.02], [.02, .03]]}}
        r = screen_signs_and_orders(prior, evaluation)
        self.assertEqual(r["chosen_fp8"], "e4")
        self.assertEqual(r["sign_decisions"], 1)
        self.assertEqual(r["order_decisions"], 1)
        self.assertEqual(r["evaluation_error_exceeds_margin"], 1)
