import unittest

from checkpoint_readout_transfer import PatchSite


class CheckpointReadoutTransferTest(unittest.TestCase):
    def test_capture_and_resume_forward_same_boundary(self):
        class FakeModel:
            def capture(self, tokens, *, through):
                return tuple(tokens), through

            def logits(self, hidden, mask, words, *, after):
                return hidden, mask, words, after

        for layer in (1, 11):
            view = PatchSite(FakeModel(), layer)
            state = view.capture(["[CLS]", "[MASK]"])
            _, mask, targets, after = view.logits(state, 1, ("clear", "confusing"))
            self.assertEqual(state[1], after)
            self.assertEqual(mask, 1)
            self.assertEqual(targets, ("clear", "confusing"))
