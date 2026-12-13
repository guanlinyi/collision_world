"""Test pose recovery independently of the precomputed video estimates."""

import unittest
from unittest.mock import patch

import numpy as np

from .fit import fit, road_axes, yaw_rotation

# Discovery from the module root also works in a standalone copy of from_video.
if "." in __package__:
    from ..camera.geometry import Camera
    from . import demo
else:
    from camera.geometry import Camera

    from estimate_geometry.from_video.pose import demo


class PoseTests(unittest.TestCase):
    def test_exact_projected_shell(self):
        # A true horizontal road with a known synthetic camera, separate from the sample.
        camera = Camera(3840, 2160, 1850, np.array([0.0, -0.8, -0.6]), 25)
        basis = road_axes(camera, [(0, 300), (0, 510), (0, 790)])
        np.testing.assert_allclose(basis @ basis.T, np.eye(3), atol=1e-9)
        shape = next(iter(demo.read_json("vehicles.json").values()))
        center = camera.intersect([1300, 1400], shape["half_extents_m"][2])
        angle = np.deg2rad(3.0)
        pixels = camera.project(np.array(shape["support_m"]) @ yaw_rotation(angle) @ basis + center)
        estimate = fit(camera, basis, pixels, shape)
        np.testing.assert_allclose(estimate.center_m, center, atol=1e-5)
        self.assertAlmostEqual(estimate.yaw_deg, 3.0, places=4)
        self.assertEqual(estimate.box_m.shape, (8, 3))

    def test_reject_truncated_mask(self):
        camera = Camera(3840, 2160, 1850, np.array([0.0, -0.8, -0.6]), 25)
        with self.assertRaisesRegex(ValueError, "Truncated"):
            fit(camera, np.eye(3), [[0, 50], [50, 80], [50, 50]], {})

    def test_single_frame_without_reading_reference(self):
        read = demo.read_json

        def allowed(name):
            self.assertIn(name, ("observations.json", "vehicles.json"))
            return read(name)

        with patch.object(demo, "read_json", side_effect=allowed):
            result = demo.reconstruct()
        reference = read("reference.json")
        measured = demo.compare(result["profile"], reference)
        box = demo.compare(result["box"], reference)
        self.assertLess(max(measured["center_cm"]), 5)
        self.assertLess(measured["relative_cm"], 5)
        self.assertLess(max(measured["forward_deg"]), 0.5)
        self.assertGreater(min(box["center_cm"]), 20)


if __name__ == "__main__":
    unittest.main()
