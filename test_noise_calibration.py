import unittest

import numpy as np

from blind_discrimination import HELD_OUT_FAMILY
from noise_calibration import ALPHA, CASES, METHODS, REGIMES, log_tail, sham_variance, trial


class NoiseCalibrationTests(unittest.TestCase):
    def test_sham_centering_and_degrees_of_freedom(self):
        x = np.array([-1., 0., 1.])
        self.assertEqual(sham_variance(x), (1., 2))
        self.assertEqual(sham_variance(x + 100), (1., 2))
        with self.assertRaises(ValueError):
            sham_variance(np.zeros(17))

    def test_finite_sham_uncertainty_and_scale_invariance(self):
        df = 16
        q = df * (ALPHA ** (-2. / df) - 1.)
        self.assertAlmostEqual(float(np.exp(log_tail(q, 1., df))), ALPHA)
        self.assertLess(float(np.exp(log_tail(q, 1.))), ALPHA)
        self.assertAlmostEqual(log_tail(q, 1., df), log_tail(9*q, 9., df))

    def test_empirical_simple_null_size(self):
        rng = np.random.default_rng(775)
        q = rng.chisquare(2, size=100_000)
        v = rng.chisquare(16, size=len(q)) / 16
        good = (log_tail(q, v, 16) <= np.log(ALPHA)).mean()
        plugin = (log_tail(q, v) <= np.log(ALPHA)).mean()
        self.assertLess(abs(good - ALPHA), .003)
        self.assertGreater(plugin - good, .012)

    def test_fixture_reproducibility_and_stale_control(self):
        a, degenerate = trial(np.random.SeedSequence(505), HELD_OUT_FAMILY)
        b, _ = trial(np.random.SeedSequence(505), HELD_OUT_FAMILY)
        self.assertFalse(degenerate)
        self.assertEqual(a.shape, (len(REGIMES), len(CASES), len(METHODS)))
        np.testing.assert_array_equal(a, b)
        np.testing.assert_array_equal(a[1, :, 0], a[2, :, 0])


if __name__ == "__main__":
    unittest.main()
