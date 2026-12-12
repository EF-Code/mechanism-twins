import unittest

import numpy as np

from live_precision_audit import effect, split_error, summarize


class LinearReadout:
    def readout(self, activation, position, words):
        return float(sum(activation[:, 0].tolist()))


class LivePrecisionTest(unittest.TestCase):
    def test_identical_donor_has_no_effect(self):
        model = LinearReadout()
        recipient = np.arange(22, dtype=np.float32).reshape(11, 2) * np.float32(.013)
        for site in ("fp32", "fp16", "bf16"):
            for other in ("fp32", "fp16", "bf16"):
                self.assertEqual(effect(model, recipient, recipient[4], (), site, other), 0)

    def test_factorial_partition_reconstructs_full_error(self):
        ref = np.array([1., 2., 3.])
        site = np.array([1.25, 2.125, 3.])
        other = np.array([1., 1.75, 3.125])
        full = np.array([1.375, 1.875, 3.])
        terms = split_error(ref, site, other, full)
        np.testing.assert_array_equal(sum(terms), full - ref)
        np.testing.assert_array_equal(terms[-1], [0.125, 0., -0.125])

    def test_rank_and_sign_distinguish_ties_from_reversals(self):
        baseline = [[.3, .5], [.1, .2], [0., -.4]]
        stored = [[.05, .1], [.1, .1], [.01, .5]]
        s = summarize(baseline, stored)
        self.assertEqual(s["sign_reversals"], 1)
        self.assertEqual(s["zero_reference_became_nonzero"], 1)
        self.assertEqual(s["relative_error_denominator"], 5)
        self.assertEqual(s["within_adjective_subject_new_ties"], 1)
        self.assertEqual(s["within_adjective_subject_inversions"], 3)

    def test_no_relative_error_for_zero_reference(self):
        s = summarize([[0., 0.]], [[0., .1]])
        self.assertIsNone(s["max_relative_nonzero"])
        self.assertEqual(s["within_adjective_subject_comparisons"], 0)
