"""Independent synthetic projections and one real simulator frame."""

import hashlib
import json
import unittest

import cv2
import numpy as np

if __package__:
    from .demo import SAMPLE
    from .geometry import Camera, InsufficientEvidence, calibrate
    from .measure import measure
else:
    from demo import SAMPLE
    from geometry import Camera, InsufficientEvidence, calibrate
    from measure import measure


def observations():
    """Generate projections in a known test rig, with no lane fitting."""
    focal = 1680.0
    phi = np.deg2rad(53)
    up = np.array([0.0, -np.sin(phi), -np.cos(phi)])
    camera = Camera(3840, 2160, focal, up, 24.0)
    across = np.cross(up, [1, 0, 0])
    lanes = []
    for offset in (-3.5, 0, 3.5):
        ground = -camera.height_m * up + (offset + 8) * across
        y = camera.project(ground)[1] - 1080
        lanes.append([0.0, y])
    poles = []
    for x in (-13.0, 13.0):
        base = np.array([x, 0.0, 0.0]) - camera.height_m * up + 13 * across
        start, end = camera.project([base, base + up * 5]) - [1920, 1080]
        normal = (end - start)[::-1] * [1.0, -1.0]
        poles.append([*start, *(normal / np.linalg.norm(normal))])
    return camera, lanes, poles


class GeometryTests(unittest.TestCase):
    def test_recover_known_projection(self):
        original, lanes, poles = observations()
        recovered, _ = calibrate((3840, 2160), lanes[::-1], poles, 3.5)
        self.assertAlmostEqual(recovered.focal_px, original.focal_px)
        self.assertAlmostEqual(recovered.height_m, original.height_m)
        np.testing.assert_allclose(recovered.up, original.up, atol=1e-9)

    def test_width_changes_scale_only(self):
        _, lanes, poles = observations()
        first, _ = calibrate((3840, 2160), lanes, poles, 3.5)
        other, _ = calibrate((3840, 2160), lanes, poles, 3.2)
        self.assertEqual(first.focal_px, other.focal_px)
        np.testing.assert_allclose(first.up, other.up)
        self.assertAlmostEqual(first.height_m / other.height_m, 3.5 / 3.2)

    def test_point_reprojection_and_height(self):
        camera, _, _ = observations()
        pixels = [[620, 1600], [1100, 1850]]
        xyz = camera.intersect(pixels, 0.8)
        np.testing.assert_allclose(camera.project(xyz), pixels)
        np.testing.assert_allclose(xyz @ camera.up + camera.height_m, 0.8)

    def test_reject_missing_or_conflicting_evidence(self):
        camera, lanes, poles = observations()
        with self.assertRaises(InsufficientEvidence):
            calibrate((3840, 2160), lanes, [poles[0], poles[0]], 3.5)
        with self.assertRaises(InsufficientEvidence):
            calibrate((3840, 2160), [lanes[0]] * 3, poles, 3.5)
        with self.assertRaises(ValueError):
            calibrate((3840, 2160), lanes, poles, -3.5)
        with self.assertRaises(InsufficientEvidence):
            camera.intersect([1920, -2000])
        with self.assertRaises(ValueError):
            camera.project([1, 1, -2])

    def test_reject_two_conflicting_focal_clusters(self):
        camera, lanes, original = observations()
        # The same lanes and tilt can support different pole vanishing points.
        # Add a second well-separated pair with a contradictory focal length.
        wrong_focal = 1.2 * camera.focal_px
        vanishing = camera.up[:2] / camera.up[2] * wrong_focal**2 / camera.focal_px
        extra = []
        for x in (-1350, 1350):
            p = np.array([x, 120])
            normal = (vanishing - p)[::-1] * [1, -1]
            extra.append([*p, *normal])
        other, _ = calibrate((3840, 2160), lanes, extra, 3.5)
        self.assertAlmostEqual(other.focal_px, wrong_focal)
        with self.assertRaisesRegex(InsufficientEvidence, "incompatible"):
            calibrate((3840, 2160), lanes, original + extra, 3.5)

    def test_empty_frame(self):
        with self.assertRaises(InsufficientEvidence):
            measure(np.zeros((2160, 3840), dtype=np.uint8), 3.5)

    def test_carla_frame(self):
        image = SAMPLE.read_bytes()
        gray = cv2.imdecode(np.frombuffer(image, np.uint8), cv2.IMREAD_GRAYSCALE)
        camera, evidence = measure(gray, 3.5)
        reference = json.loads(SAMPLE.with_name("reference.json").read_bytes())
        self.assertEqual(hashlib.sha256(image).hexdigest(), reference["grayscale_sha256"])
        self.assertGreaterEqual(len(evidence["focal_votes_px"]), 2)
        self.assertLess(abs(camera.height_m - reference["height_m"]), 0.03)
        self.assertLess(abs(camera.focal_px - reference["focal_px"]), 1.2)
        self.assertLess(np.linalg.norm(camera.up - reference["up"]), 0.001)


if __name__ == "__main__":
    unittest.main()
