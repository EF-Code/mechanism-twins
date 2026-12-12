import unittest

import numpy as np

from blind_discrimination import HELD_OUT_FAMILY
from near_absence import ALPHA, BUDGETS, CASES, METHODS, composite_p, geometry, scores, trial


class NearAbsenceTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(7320)
        coefficients = np.stack((np.cos(np.arange(6)), np.sin(np.arange(6))))
        self.candidates = self.rng.normal(size=(8, 1)) + self.rng.normal(size=(8, 2)) @ coefficients

    def test_affine_projection_and_common_offsets(self):
        x = self.candidates
        center, basis = geometry(x)
        self.assertEqual(basis.shape, (8, 2))
        y = self.rng.normal(size=(11, 8))
        s = scores(x, y, center, basis)
        orthogonal = (y - center) - ((y - center) @ basis) @ basis.T
        np.testing.assert_allclose(s[:, 0] - s[:, 1], (orthogonal ** 2).sum(axis=1))
        offset = self.rng.normal(size=8)
        perm = self.rng.permutation(x.shape[1])
        z = x[:, perm] + offset[:, None]
        np.testing.assert_allclose(s, scores(z, y + offset, *geometry(z)))

    def test_identical_candidates_and_degenerate_rank(self):
        x = np.full((4, 6), 1.1)
        center, basis = geometry(x)
        self.assertEqual(basis.shape, (4, 0))
        s = scores(x, np.full((2, 4), 2.1), center, basis)
        np.testing.assert_allclose(s[:, 0], 4)
        np.testing.assert_array_equal(s[:, 1], 0)

    def test_composite_requires_rejecting_every_null(self):
        observed = np.array([[2.0, 5.0]])
        null = np.zeros((6, 39, 2))
        null[3, :, 0] = 2.0  # ties count against rejection
        p = composite_p(observed, null)
        np.testing.assert_allclose(p, [[1.0, .025]])
        np.testing.assert_array_equal(p <= ALPHA, [[False, True]])

    def test_reproducible_fixture_and_orthogonal_bias_control(self):
        seed = lambda: np.random.SeedSequence(8633)
        first = trial(seed(), HELD_OUT_FAMILY, 39)
        second = trial(seed(), HELD_OUT_FAMILY, 39)
        self.assertEqual(first.shape, (len(BUDGETS), len(CASES), len(METHODS)))
        np.testing.assert_array_equal(first, second)
        np.testing.assert_array_equal(first[:, 0, 2], first[:, 4, 2])


if __name__ == "__main__":
    unittest.main()
