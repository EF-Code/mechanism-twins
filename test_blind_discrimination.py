import unittest
try:
    import numpy as np
except ModuleNotFoundError as exc:
    if exc.name != "numpy":
        raise
    raise unittest.SkipTest("NumPy is required for the discrimination benchmark") from exc

import blind_discrimination as b


class BlindDiscriminationTest(unittest.TestCase):
    def test_exact_observational_equivalence_in_every_family(self):
        x = b.latent_examples(np.random.default_rng(721), 100)
        for family in b.FAMILIES:
            with self.subTest(family=family):
                np.testing.assert_array_equal(np.ptp(b.signatures(x, family, b.PAIR_ANGLES), axis=1),
                                              np.zeros(len(x)))

    def test_patch_selector_never_repeats(self):
        x = np.random.default_rng(1).normal(size=(50, b.SLOTS))
        order = b.active_order(x, 32)
        self.assertEqual(len(set(order)), 32)
        np.testing.assert_array_equal(order[:8], b.active_order(x, 8))

    def test_blind_losses_permute_with_anonymous_slots(self):
        p = np.array([[3, 2, 1], [1, 5, 2]])
        target = np.array([1, 2])
        order = [2, 0, 1]
        np.testing.assert_array_equal(b.rank_losses(p, target)[order],
                                      b.rank_losses(p[:, order], target))

    def test_ties_get_fractional_credit(self):
        duplicate = np.array([2., 2., 3.])
        q = np.array([[1., 1., -1.]])
        m = b.reveal_metrics(duplicate, 1, q, np.array([0, 0, 1]))
        self.assertEqual(m, {"exact": .5, "pair": 1., "query_mae": 0.})

    def test_reject_option(self):
        self.assertFalse(b.reject_all(np.array([0., 1.]), 0))
        self.assertFalse(b.reject_all(np.array([10., 1., 0.]), 4))
        self.assertTrue(b.reject_all(np.array([10., 1., 5.]), 4))
        with self.assertRaises(ValueError):
            b.reject_all(np.array([0., 1.]), 3)

    def test_no_intervention_is_chance(self):
        trial = b.trial(np.random.SeedSequence(23), b.HELD_OUT_FAMILY)
        for outcome in trial.values():
            self.assertAlmostEqual(outcome[0]["exact"], 1 / b.SLOTS)
            self.assertAlmostEqual(outcome[0]["pair"], 1 / (b.SLOTS // 2))


if __name__ == "__main__":
    unittest.main()

