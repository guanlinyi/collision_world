"""Tests for the independent solid-boundary recovery path."""

import json
import unittest
from copy import deepcopy
from pathlib import Path

import numpy as np

from .geometry import InsufficientEvidence
from .sequence import estimate, find_rows

HERE = Path(__file__).resolve().parent


class SequenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.sequences = json.loads((HERE / "line_tracks.json").read_bytes())

    def test_recovered_lens_and_road_heights(self):
        runs = {k: estimate(v) for k, v in self.sequences.items()}
        refs = json.loads((HERE / "track_reference.json").read_bytes())
        self.assertEqual(set(runs), set("QRWXYZ"))
        for name, cameras in runs.items():
            self.assertEqual(len(cameras), 12)
            ref = refs[name]
            for step, camera in cameras.items():
                with self.subTest(clip=name, step=step):
                    target = ref["frames"][str(step)]
                    self.assertLess(abs(camera.focal_px - ref["focal_px"]), 0.55)
                    self.assertLess(abs(camera.height_m - target["height_m"]), 0.0031)
                    self.assertLess(np.linalg.norm(camera.up - target["up"]), 0.0003)

    def test_missing_solid_line(self):
        lines = self.sequences["Q"][0]["lines"]
        with self.assertRaises(InsufficientEvidence):
            find_rows([row for row in lines if row[0] == "dash"])

    def test_cannot_skip_an_intervening_mark(self):
        lines = self.sequences["Q"][0]["lines"]
        _, group = find_rows(lines)
        with self.assertRaises(InsufficientEvidence):
            find_rows([*lines, ["dash", 0, float(group[:, 1].mean())]])

    def test_too_few_verticals(self):
        frames = deepcopy(self.sequences["W"])
        for row in frames[5:]:
            row["poles"] = []
        with self.assertRaisesRegex(InsufficientEvidence, "uprights"):
            estimate(frames)

    def test_metric_scale_is_external(self):
        records = self.sequences["Y"]
        original, scaled = estimate(records), estimate(records, 3.85)
        for step, camera in original.items():
            self.assertAlmostEqual(scaled[step].focal_px, camera.focal_px)
            self.assertAlmostEqual(scaled[step].height_m, 1.1 * camera.height_m, places=9)


if __name__ == "__main__":
    unittest.main()
