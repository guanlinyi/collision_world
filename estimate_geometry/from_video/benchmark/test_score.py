"""Exercise scoring boundaries and check the numerical archives, without third-party packages."""

import json
import unittest
from copy import deepcopy

if __package__:
    from .metrics import aggregate, frame_error, score_film
    from .score import DATA, evaluate, load_group
else:
    from metrics import aggregate, frame_error, score_film
    from score import DATA, evaluate, load_group


class ScoreTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.catalog = json.loads((DATA / "catalog.json").read_bytes())
        cls.development = load_group("development", cls.catalog)

    def test_archives(self):
        for name, info in self.catalog.items():
            films = load_group(name, self.catalog)
            for method in info["methods"]:
                result = evaluate(films, method, "conditional")["summary"]
                self.assertEqual(result["films"], len(films))
                self.assertEqual(
                    sum(result[k] for k in ("correct", "unknown", "wrong", "missing")),
                    result["films"],
                )

    def test_reject_mismatched_catalog(self):
        corrupt = deepcopy(self.catalog)
        corrupt["development"]["sha256"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "Unexpected bytes"):
            load_group("development", corrupt)

    def test_later_throttle_keeps_event_but_changes_support(self):
        before = load_group("subtle", self.catalog)
        after = load_group("stress", self.catalog)
        for a, b in zip(("S", "T", "U", "V"), ("AA", "AB", "AC", "AD"), strict=True):
            self.assertEqual(before[a]["first_contact"], after[b]["first_contact"])
            self.assertNotEqual(before[a]["drive"], after[b]["drive"])
        self.assertEqual(score_film(before["T"], "repeated")["decision"], 40)
        self.assertEqual(score_film(after["AB"], "repeated")["decision"], "unknown")
        self.assertTrue(score_film(after["AB"], "once")["joint"])

    def test_contact_abstention_survives_geometry_refinements(self):
        clips = load_group("combined", self.catalog)
        self.assertEqual(clips["AH"]["first_contact"], 40)
        for method in ("once", "repeated", "aligned", "standing"):
            with self.subTest(method=method):
                result = evaluate(clips, method, "conditional")
                self.assertEqual(result["summary"]["geometry"], 4)
                self.assertEqual(result["summary"]["joint"], 3)
                self.assertEqual(result["films"]["AH"]["decision"], "unknown")
                cautious = evaluate(clips, method, "conservative")
                self.assertEqual(cautious["summary"]["joint"], 0)

    def test_frozen_comparison_and_drive_counts(self):
        old = evaluate(self.development, "once", "conditional")
        new = evaluate(self.development, "repeated", "conditional")
        self.assertEqual((old["summary"]["joint"], new["summary"]["joint"]), (13, 14))
        self.assertEqual(new["summary"]["all_views"], 12)
        self.assertEqual(new["summary"]["drives"], 12)
        self.assertEqual(old["films"]["G"]["peaks"]["camera_cm"]["step"], 55)
        self.assertAlmostEqual(old["films"]["G"]["peaks"]["camera_cm"]["value"], 5.597404, places=5)
        conservative = evaluate(self.development, "repeated", "conservative")
        self.assertEqual(conservative["summary"]["joint"], 7)

    def test_no_camera_is_not_clear(self):
        films = load_group("transfer", self.catalog)
        rows = evaluate(films, "repeated", "conditional")
        self.assertEqual(rows["summary"]["missing"], 2)
        self.assertEqual(rows["summary"]["films"], 4)
        self.assertEqual(rows["films"]["Q"]["expected"], "clear")
        self.assertFalse(rows["films"]["Q"]["joint"])
        repair = load_group("repair", self.catalog)
        self.assertEqual(films["Q"]["drive"], repair["Q"]["drive"])

    def test_transfer_and_repair_are_not_new_drives(self):
        originals = load_group("transfer", self.catalog)
        repair = load_group("repair", self.catalog)
        extension = load_group("extension", self.catalog)
        for k, film in repair.items():
            self.assertEqual(film["drive"], originals[k]["drive"])
            self.assertEqual(film["first_contact"], originals[k]["first_contact"])
        prior_ids = {row["drive"] for row in originals.values()}
        self.assertTrue(prior_ids.isdisjoint(row["drive"] for row in extension.values()))
        result = evaluate(extension, "repeated", "conditional")
        self.assertEqual((result["summary"]["joint"], result["summary"]["drives"]), (4, 4))
        peak = result["films"]["Z"]["peaks"]["camera_cm"]
        self.assertEqual(peak["step"], 48)
        self.assertAlmostEqual(peak["value"], 3.096934, places=5)

    def test_ambiguity_is_visible_under_conservative_policy(self):
        samples = load_group("subtle", self.catalog)
        result = evaluate(samples, "repeated", "conservative")["summary"]
        self.assertEqual((result["geometry"], result["unknown"], result["joint"]), (4, 4, 0))

    def test_one_rendering_can_fail_a_drive(self):
        films = {key: deepcopy(self.development[key]) for key in ("C", "E")}
        films["C"]["runs"]["repeated"]["decisions"]["conditional"] = "unknown"
        summary = evaluate(films, "repeated", "conditional")["summary"]
        self.assertEqual((summary["joint"], summary["drives"], summary["all_views"]), (1, 1, 0))

    def test_centres_can_pass_while_inter_vehicle_distance_fails(self):
        frame = deepcopy(self.development["G"]["runs"]["repeated"]["frames"][0])
        frame["estimate"] = deepcopy(frame["reference"])
        for car, shift in zip(frame["estimate"], (0.04, -0.04), strict=True):
            car["camera_m"][2] += shift
        errors = frame_error(frame)["errors"]
        self.assertAlmostEqual(errors["camera_cm"], 4)
        self.assertAlmostEqual(errors["relative_cm"], 8)

    def test_contact_must_match_the_first_step(self):
        film = deepcopy(self.development["B"])
        film["runs"]["repeated"]["decisions"]["conditional"] = film["first_contact"] - 1
        result = score_film(film, "repeated")
        self.assertTrue(result["geometry"])
        self.assertEqual(result["event"], "wrong")
        self.assertFalse(result["joint"])

    def test_missing_target_fails_even_with_21_samples(self):
        film = deepcopy(self.development["B"])
        film["first_contact"] = 0
        film["runs"]["repeated"]["decisions"]["conditional"] = 0
        result = score_film(film, "repeated")
        self.assertEqual(result["sample_count"], 21)
        self.assertEqual(result["event"], "correct")
        self.assertFalse(result["covered"])
        self.assertFalse(result["joint"])

    def test_malformed_input(self):
        film = deepcopy(self.development["G"])
        frames = film["runs"]["once"]["frames"]
        frames[0]["step"] = frames[1]["step"]
        with self.assertRaises(ValueError):
            score_film(film, "once")
        frames[1]["estimate"][1]["road_m"][0] = float("nan")
        with self.assertRaises(ValueError):
            frame_error(frames[1])
        with self.assertRaises(ValueError):
            aggregate({})


if __name__ == "__main__":
    unittest.main()
