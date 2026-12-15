import unittest
from unittest.mock import patch

import numpy as np

from replay_runtime_audit import selective


class SelectiveReplayTest(unittest.TestCase):
    def test_only_uncertain_endpoints_are_replayed_once(self):
        half = np.array([[1], [1], [1], [2]], dtype=np.float16)
        slots = [1.0001, 1.0002, 1.0003, 2.0]
        i, j = np.triu_indices(4, 1)
        with patch("replay_runtime_audit.exact_effect", side_effect=lambda model, slot: slot) as exact:
            actual, count = selective(None, slots, half, 0.0, i, j)
        self.assertEqual(count, 3)
        self.assertEqual(exact.call_count, 3)
        np.testing.assert_array_equal(actual, -np.ones((6, 1)))

    def test_zero_replay_preserves_confident_order(self):
        half = np.array([[1], [2]], dtype=np.float16)
        actual, count = selective(None, [], half, 0.5, *np.triu_indices(2, 1))
        self.assertEqual(count, 0)
        np.testing.assert_array_equal(actual, [[-1]])
