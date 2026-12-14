import json
from pathlib import Path
import unittest

from heldout_readout_audit import PAIRS, SUBJECTS, TEMPLATES, tokens


class HeldOutReadoutAuditTest(unittest.TestCase):
    def test_patches_align_with_donor_and_shifted_mask(self):
        masks = []
        for text in TEMPLATES.values():
            recipient, site, mask = tokens(text, SUBJECTS[0], PAIRS[0][0])
            donor, site2, mask2 = tokens(text, SUBJECTS[0], PAIRS[0][1])
            self.assertEqual((site, mask), (site2, mask2))
            self.assertEqual([i for i, (a, b) in enumerate(zip(recipient, donor)) if a != b], [site])
            masks.append(mask)
        self.assertNotEqual(*masks)

    def test_calibration_and_transfer_vocabulary_do_not_overlap(self):
        earlier = json.loads((Path(__file__).parent / "results/fp16_readout_audit.json").read_text())
        old_nouns = {n for g in earlier["grids"].values() for n in g["subjects"]}
        old_words = {w for g in earlier["grids"].values() for p in g["pairs"] for w in p}
        self.assertFalse(old_nouns & set(SUBJECTS))
        self.assertFalse(old_words & {w for pair in PAIRS for w in pair})
