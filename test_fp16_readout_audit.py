import unittest

import numpy as np

from fp16_readout_audit import LAYOUTS, delta, sweep_gate


class FP16ReadoutAuditTest(unittest.TestCase):
    def test_same_logits_have_zero_effect_in_every_arm(self):
        for layout in LAYOUTS:
            self.assertEqual(delta([[8.125, 7.125], [8.125, 7.125]], layout), 0)

    def test_quantizing_before_subtraction_can_erase_an_effect(self):
        logits = [[8.0, 7.0], [8.0002, 7.0]]
        reference = delta(logits, "fp32")
        self.assertGreater(reference, 0)
        self.assertEqual(delta(logits, "fp16_logits"), 0)
        self.assertEqual(delta(logits, "fp16_contrasts"), 0)
        self.assertAlmostEqual(delta(logits, "fp16_delta"), reference, places=7)

    def test_fp32_matches_project_contrast_then_effect_arithmetic(self):
        pair = np.array([[14.256, 8.13], [14.226, 8.152]], dtype=np.float32)
        self.assertEqual(delta(pair, "fp32"),
                         float(pair[1, 0] - pair[1, 1]) - float(pair[0, 0] - pair[0, 1]))

    def test_gate_defers_small_signs_and_close_orders(self):
        method = "test_readout"
        original = {"metrics_vs_fp32": {method: {"max_absolute": .01}}}
        disjoint = {"effects": {"fp32_activation__fp32": [[.005, .1], [.004, .05]],
                               method: [[-.005, .095], [.004, .06]]}}
        r = sweep_gate(original, disjoint, method)
        self.assertEqual((r["signs_screened"], r["orders_screened"]), (2, 1))
        self.assertEqual((r["sign_disagreements"], r["order_disagreements"]), (0, 0))

    def test_invalid_layout_or_nonfinite_readout_raises(self):
        for data, method in [([[1, 2]], "fp32"), ([[np.inf, 1], [0, 1]], "fp32"),
                             ([[70000, 0], [0, 1]], "fp16_logits"),
                             ([[0, 1], [1, 0]], "unknown")]:
            with self.assertRaises(ValueError):
                delta(data, method)
