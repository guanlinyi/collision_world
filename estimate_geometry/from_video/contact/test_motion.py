"""CPU regression and rejection tests for the published numeric subset."""

import json
import unittest
from pathlib import Path

import numpy as np

if __package__:
    from .motion import _chord, decide, estimate
else:
    from motion import _chord, decide, estimate


class TestMotion(unittest.TestCase):
    def setUp(self):
        data = Path(__file__).with_name("observations.json")
        self.samples = json.loads(data.read_text(encoding="utf-8"))

    def test_recorded_fits(self):
        # Regression targets from the full precision runs, not sensor labels.
        targets = {
            "micro_1": ("clear", 0.885703383),
            "micro_2": ("+3", 0.940184875),
            "boundary_1": ("+2", 0.993901164),
            "boundary_2": ("unknown", 0.566310243),
        }
        for name, (expected, support) in targets.items():
            with self.subTest(name=name):
                result = estimate(self.samples[name])
                self.assertEqual(result.candidate, expected)
                self.assertAlmostEqual(result.support, support, delta=1e-7)
                self.assertAlmostEqual(result.support, result.analytic_support, delta=1e-6)

    def test_later_evidence_can_reverse_the_leading_hypothesis(self):
        result = estimate(self.samples["review_V"])
        self.assertEqual(result.candidate, "+3")
        self.assertEqual([row.through for row in result.history], [6, 10, 14, 28, 52])
        self.assertEqual([row.best for row in result.history], ["clear", "clear", "+3", "+3", "+3"])
        expected = [0.228320, 0.263470, 0.503334, 0.870852, 0.956787]
        np.testing.assert_allclose([row.support for row in result.history], expected, atol=1e-6)

    def test_prefix_score_does_not_reuse_later_measurements(self):
        original = self.samples["review_AB"]
        positions = np.array(original["late_cm"])
        positions[-1, 0] += 8.0
        before = estimate(original)
        after = estimate(dict(original, late_cm=positions))
        self.assertAlmostEqual(before.support, 0.978304, places=5)
        self.assertLess(before.history[1].support, before.history[0].support)
        self.assertEqual(
            [r.best for r in before.history[:-1]], [r.best for r in after.history[:-1]]
        )
        np.testing.assert_allclose(
            [r.support for r in before.history[:-1]],
            [r.support for r in after.history[:-1]],
            atol=1e-9,
        )
        self.assertNotAlmostEqual(before.support, after.support, places=4)

    def test_best_fit_can_be_undecided(self):
        result = estimate(self.samples["boundary_2"])
        self.assertEqual((result.best, result.nearest), ("+3", "+3"))
        self.assertEqual(result.candidate, "unknown")

    def test_three_later_measurements_recover_contact(self):
        observation = self.samples["review_AH"]
        evidence = estimate(observation)
        self.assertEqual(evidence.candidate, "+3")
        self.assertEqual([row.through for row in evidence.history], [6, 13, 27, 51])
        self.assertEqual([row.best for row in evidence.history], ["clear", "clear", "+3", "+3"])
        expected = [0.2713583033, 0.3732234351, 0.7816371616, 0.9687721948]
        np.testing.assert_allclose(
            [row.support for row in evidence.history], expected, rtol=0, atol=1e-8
        )
        self.assertAlmostEqual(evidence.analytic_support, 0.9687704784, delta=1e-8)
        self.assertEqual(decide(observation, "unknown", "competing explanations"), "+3")

    def test_missing_or_reordered_measurements_cannot_replace_a_schedule(self):
        observation = self.samples["review_AH"]
        for steps in ([9, 27, 51], [13, 27, 27], [27, 13, 51], [13, 27], [13, 27, 51, 52]):
            with self.subTest(steps=steps):
                changed = dict(observation, late_steps=steps)
                self.assertEqual(estimate(changed).candidate, "unknown")
        incomplete = dict(observation, late_cm=observation["late_cm"][:2])
        self.assertEqual(estimate(incomplete).candidate, "unknown")

    def test_constant_motion_cancels(self):
        trace = np.array([[0, 2, 5, 8, 13, 21, 34, 55]])
        np.testing.assert_allclose(_chord(trace), _chord(trace + 3 * np.arange(8) - 50))

    def test_high_support_cannot_rescue_a_bad_fit(self):
        # Artificial perturbation of the front vehicle's late measurements.
        obs = self.samples["micro_2"]
        shifted = np.asarray(obs["late_cm"]) + [0, 10]
        result = estimate(dict(obs, late_cm=shifted))
        self.assertGreater(result.support, 0.8)
        self.assertGreater(result.rms, 1.8)
        self.assertEqual(result.candidate, "unknown")

    def test_guarded_supplement(self):
        obs = self.samples["micro_2"]
        self.assertEqual(decide(obs, "unknown", "competing explanations"), "+3")
        self.assertEqual(decide(obs, "clear", "supported"), "clear")
        self.assertEqual(decide(obs, "unknown", "poor trajectory fit"), "unknown")
        self.assertEqual(decide(self.samples["boundary_1"], "unknown", "supported"), "unknown")

    def test_geometry_veto(self):
        for key, value in [("closing_cm", 0), ("body_pair", False), ("gap_lower_cm", 7)]:
            with self.subTest(key=key):
                obs = self.samples["micro_2"]
                window = [dict(row) for row in obs["contact_window"]]
                window[1][key] = value
                result = estimate(dict(obs, contact_window=window))
                self.assertEqual(result.best, "+3")
                self.assertEqual(result.candidate, "unknown")

    def test_reject_invalid_or_out_of_scope(self):
        obs = self.samples["micro_2"]
        for changes in (
            {"late_steps": [10, 14, 28]},
            {"late_cm": []},
            {"yaw_deg": 3},
            {"lateral_cm": 21},
            {"launch_cm": [0, 0]},
            {"chords_mm": []},
            {"second_differences_mm": [0] * 6},
            {"before_cm": [0, np.nan]},
        ):
            with self.subTest(changes=changes):
                self.assertEqual(estimate(dict(obs, **changes)).candidate, "unknown")


if __name__ == "__main__":
    unittest.main()
