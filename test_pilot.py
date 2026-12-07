import unittest
from pathlib import Path
import json

from pilot import evaluate, patch, split


class ControlledXorTests(unittest.TestCase):
    def setUp(self):
        self.report = evaluate()
        self.models = self.report["models"]

    def test_full_factorial_split(self):
        concordant, discordant = split()
        self.assertEqual((len(concordant), len(discordant)), (4, 4))
        self.assertEqual(len(set(concordant + discordant)), 8)
        self.assertTrue(all(r.hidden()[0] == 2*r.label-1 for r in concordant + discordant))

    def test_equal_observational_logits_and_discordant_divergence(self):
        self.assertTrue(self.report["all_concordant_logits_equal"])
        self.assertTrue(all(m["concordant_correct"] == 4 for m in self.models.values()))
        self.assertEqual(self.models["rule_only"]["discordant_correct"], 4)
        self.assertEqual(self.models["shortcut_only"]["discordant_correct"], 0)

    def test_patch_preserves_unselected_channel(self):
        concordant, _ = split()
        recipient, donor = next((r, d) for r in concordant for d in concordant if r.label != d.label)
        self.assertEqual(patch(recipient, donor, 0), (donor.hidden()[0], recipient.hidden()[1]))
        self.assertEqual(patch(recipient, donor, 1), (recipient.hidden()[0], donor.hidden()[1]))

    def test_double_dissociation(self):
        for model, active, inactive in (
            ("rule_only", "rule", "shortcut"), ("shortcut_only", "shortcut", "rule")
        ):
            effects = self.models[model]["opposite_label_patches"]
            self.assertEqual(effects[active]["flips"], 8)
            self.assertEqual(effects[inactive]["flips"], 0)
            self.assertEqual(effects[inactive]["mean_absolute_logit_change"], 0)

    def test_same_label_sham_patches(self):
        for model in self.models.values():
            for effect in model["same_label_patches"].values():
                self.assertEqual(effect, {"pairs": 8, "flips": 0, "mean_absolute_logit_change": 0})

    def test_logit_effect_detects_weak_causal_route(self):
        effects = self.models["mixed_control"]["opposite_label_patches"]
        strong, weak = effects["rule"], effects["shortcut"]
        self.assertEqual((strong["flips"], weak["flips"]), (8, 0))
        self.assertGreater(weak["mean_absolute_logit_change"], 0)
        self.assertAlmostEqual(strong["mean_absolute_logit_change"], 3*weak["mean_absolute_logit_change"], places=7)

    def test_checked_in_report(self):
        path = Path(__file__).with_name("results") / "controlled_xor.json"
        self.assertEqual(json.loads(path.read_text(encoding="utf-8")), self.report)


if __name__ == "__main__":
    unittest.main()
