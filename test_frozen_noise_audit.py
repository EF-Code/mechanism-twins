import unittest

import numpy as np

from frozen_noise_audit import MODES, SUBJECTS, WORDS, roundtrip


class FrozenNoiseAuditTests(unittest.TestCase):
    def test_identity_storage_is_lossless_and_independent_copy(self):
        x = np.array([1.0001, -.0001], dtype=np.float32)
        y = roundtrip(x, "fp32")
        np.testing.assert_array_equal(x, y)
        self.assertFalse(np.shares_memory(x, y))

    def test_bfloat16_ties_round_to_even(self):
        x = np.array([0x3F808000, 0x3F818000, 0xBF818000], dtype=np.uint32).view(np.float32)
        expect = [0x3F800000, 0x3F820000, 0xBF820000]
        np.testing.assert_array_equal(roundtrip(x, "bf16").view(np.uint32), expect)

    def test_explicit_binary16_roundtrip(self):
        x = np.array([1.0007, -1.0007], dtype=np.float32)
        np.testing.assert_array_equal(roundtrip(x, "fp16"), [1+2**-10, -1-2**-10])

    def test_fixed_budget_and_unique_probes(self):
        self.assertEqual(len({(s,w) for s in SUBJECTS for w in WORDS}), 32)
        self.assertEqual(MODES, ("fp32", "fp16", "bf16"))
        with self.assertRaises(ValueError):
            roundtrip(np.array([1.], dtype=np.float32), "unsupported")


if __name__ == "__main__":
    unittest.main()
