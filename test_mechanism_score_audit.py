import unittest

import numpy as np

from blind_discrimination import rank_losses, reject_all
from mechanism_score_audit import (
    BUDGETS, cached_decision, first_rejected_loss, fp16, run,
)


class MechanismScoreAuditTest(unittest.TestCase):
    def test_distinct_rounded_inputs_can_reverse_winner(self):
        pred = np.array([[.99777335, 1.00162303], [1.00138342, 1.00018430]], dtype=np.float32)
        obs = np.array([.99914753, .99844283], dtype=np.float32)
        early = fp16(pred).astype(np.float32)
        stored = fp16(obs).astype(np.float32)
        for x, y in zip(early, stored):
            self.assertEqual(len({*x, y}), 3)
        exact = rank_losses(pred, obs)
        rounded = rank_losses(early, stored)
        self.assertLess(exact[1], exact[0])
        self.assertLess(rounded[0], rounded[1])
        self.assertEqual(cached_decision(fp16(exact), .001)[0], 1)

    def test_replay_ties_ambiguous_cutoffs_and_invalid_values(self):
        self.assertEqual(cached_decision(fp16([1., 1., 3.]), 2.), (None, False))
        self.assertEqual(cached_decision(fp16([2., 3.]), 2.), (0, None))
        self.assertEqual(cached_decision(fp16([3., 4.]), 2.), (0, True))
        self.assertEqual(cached_decision(fp16([1., 1e10]), 2.), (None, None))
        self.assertEqual(cached_decision(fp16([1., np.nan]), 2.), (None, None))
        self.assertEqual(cached_decision(fp16([1., 3.]), np.inf), (0, None))

    def test_cutoff_matches_original_predicate_on_adjacent_values(self):
        for budget in BUDGETS:
            cut = first_rejected_loss(budget)
            just_below = np.nextafter(cut, np.float32(0))
            self.assertFalse(reject_all(np.array([just_below]), budget))
            self.assertTrue(reject_all(np.array([cut]), budget))
            self.assertIsNone(cached_decision(fp16([just_below, 2.]), cut)[1])

    def test_small_audit_accepts_no_wrong_late_decision(self):
        for row in run([174202], 3)["results"][174202].values():
            self.assertEqual(row["n"], 3)
            self.assertEqual(row["late_wrong_accepted_winner"], 0)
            self.assertEqual(row["late_wrong_accepted_reject"], 0)
