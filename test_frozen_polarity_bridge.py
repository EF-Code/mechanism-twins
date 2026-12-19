import unittest
import numpy as np
from frozen_polarity_bridge import examples, FIT, HELD, encoder, frozen_delta, stats


class FrozenPolarityBridgeTests(unittest.TestCase):
    def test_holdout_and_reciprocal_pairs(self):
        train, _, y = examples(FIT)
        held, _, yy = examples(HELD)
        self.assertFalse({r[2] for r in train} & {r[2] for r in held})
        self.assertFalse({r[4] for r in train} & {r[4] for r in held})
        for rows, signs in ((train, y), (held, yy)):
            for i in range(0, len(rows), 2):
                self.assertEqual(rows[i][:4]+rows[i][5:], rows[i+1][:4]+rows[i+1][5:])
                self.assertNotEqual(rows[i][4], rows[i+1][4])
                self.assertEqual(signs[i], -signs[i+1])

    def test_frozen_module_is_odd_and_bounded(self):
        z = np.array([0, .25, 1.5, 30])
        x = frozen_delta(z, "shared")
        np.testing.assert_array_equal(x, -frozen_delta(-z, "shared"))
        self.assertTrue(np.all(np.abs(x)<=2))

    def test_encoder_has_no_access_to_held_rows(self):
        x = np.array([[-1, 0], [1, 0], [-1, 2], [1, 2]],dtype=float)
        mean, w = encoder(x, np.array([-1, 1, -1, 1]))
        np.testing.assert_array_equal(np.sign((x-mean)@w), [-1,1,-1,1])

    def test_flips_and_collateral_exclusions(self):
        a = np.array([[1.,0.,0.],[1.,0.,0.]])
        d = np.array([[0.,1.,4.],[1.,0.,0.]])
        b = np.array([[0.,1.,0.],[0.,1.,0.]])
        m = stats(b, d, a, np.array([[0,1],[0,1]]))
        self.assertEqual((m["reference_flips"],m["eligible_flip_hits"],m["extra_flips"]),(1,1,1))
        self.assertEqual(m["unrelated_logit_rms_vs_no_edit"],0)
        self.assertAlmostEqual(m["unrelated_logit_rms_vs_donor"], np.sqrt(8))


if __name__ == "__main__":
    unittest.main()
