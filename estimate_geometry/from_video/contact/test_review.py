"""Regression tests on the original recordings and the newly shifted pair."""

from copy import deepcopy
import json
import unittest

if __package__:
    from estimate_geometry.from_video.contact import review as module
else:
    # The contact directory can also run the standalone motion tests.
    module = None


@unittest.skipIf(module is None, "Run package integration tests from the repository root")
class ReviewTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.catalog = json.loads((module.DATA / "catalog.json").read_bytes())
        cls.obs = json.loads((module.HERE / "observations.json").read_bytes())
        cls.packets = json.loads((module.HERE / "review_inputs.json").read_bytes())

    def test_required_samples_and_endpoint_removal(self):
        offsets = [13, 27, 51]
        steps = [*range(36, 44), 50, 64, 88]
        self.assertTrue(module.has_support(steps, 37, offsets))
        for removed in steps:
            remaining = [x for x in steps if x != removed]
            self.assertFalse(module.has_support(sorted([35, *remaining, 44, 90]), 37, offsets))
            self.assertFalse(module.has_support(remaining, 37, offsets))
        self.assertFalse(module.has_support(steps + [88], 37, offsets))

    def test_frozen_and_recomputed_results(self):
        for group, clip, count in [("combined", "AH", 4), ("shifted", "AJ", 2)]:
            with self.subTest(group=group):
                films = module.load_group(group, self.catalog)
                original = deepcopy(films)
                rows = module.compare(films, self.packets[group], self.obs)
                self.assertEqual(films, original)
                self.assertEqual(module.aggregate(rows["before"])["joint"], count - 1)
                self.assertEqual(module.aggregate(rows["after"])["joint"], count)
                self.assertEqual(module.aggregate(rows["conservative"])["joint"], 0)
                self.assertEqual(rows["before"][clip]["decision"], "unknown")
                self.assertEqual(rows["after"][clip]["decision"], 40)
                for k in films:
                    self.assertEqual(rows["before"][k]["peaks"], rows["after"][k]["peaks"])
                    if k != clip:
                        self.assertEqual(rows["before"][k], rows["after"][k])

    def test_rejected_or_absent_packet_preserves_previous_decision(self):
        films = module.load_group("shifted", self.catalog)
        run = films["AJ"]["runs"][module.METHOD]
        packet = self.packets["shifted"]["AJ"]
        steps = [frame["step"] for frame in run["frames"]]
        self.assertEqual(module.supplement(run["decisions"], steps, None, self.obs), "unknown")
        for stage in ["initial", "ground", "conditional"]:
            answers = dict(run["decisions"], **{stage: "clear"})
            result = module.supplement(answers, steps, packet, self.obs)
            self.assertEqual(result, answers["conditional"])
