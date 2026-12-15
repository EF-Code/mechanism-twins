import unittest

import numpy as np

from order_margin_audit import margins, screen, stress_subset


class OrderMarginTest(unittest.TestCase):
    def test_common_mode_error_cancels_within_each_column(self):
        ref = np.zeros((3, 2))
        other = [[10, -20], [11, -20], [12, -19]]
        self.assertEqual(margins(ref, other), {"endpoint": 40, "gap": 2})

    def test_replay_counts_unique_slots_and_includes_boundary_ties(self):
        measured = [[0], [1], [2]]
        result = screen(measured, measured, 1)
        self.assertEqual(result, dict(total=3, accepted=1, wrong=0, replay_pairs=2, replay_slots=3))

    def test_inverted_order_counts_only_when_accepted(self):
        ref, trial = [[0], [1]], [[2], [0]]
        self.assertEqual(screen(ref, trial, 1)["wrong"], 1)
        self.assertEqual(screen(ref, trial, 2)["wrong"], 0)

    def test_near_ties_are_selected_per_column_without_target(self):
        data = [[0, 0], [0, 10], [2, 20], [3, 21]]
        mask = stress_subset(data)
        np.testing.assert_array_equal(mask.sum(axis=0), [3, 3])
        self.assertTrue(mask[0, 0])
        self.assertFalse(mask[2, 1])
