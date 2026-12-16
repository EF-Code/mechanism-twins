import unittest

import numpy as np

from bert_score_storage_audit import compare, screened


class BertScoreStorageTest(unittest.TestCase):
    def test_final_bins_resolve_only_strict_minimum(self):
        self.assertEqual(screened(np.array([.1, .2, .3], dtype=np.float32)), (0,))
        self.assertIsNone(screened(np.array([.1, .100001, .3], dtype=np.float32)))
        self.assertIsNone(screened(np.array([.1, 1e8, .3], dtype=np.float32)))

    def test_effect_rounding_can_change_the_live_style_decision(self):
        pred = np.array([[.99777335, 1.00162303], [1.00138342, 1.00018430]], dtype=np.float32)
        obs = np.array([.99914753, .99844283], dtype=np.float32)
        self.assertEqual(compare(pred, obs, (pred, obs)), (1, 0, 0, 0))
