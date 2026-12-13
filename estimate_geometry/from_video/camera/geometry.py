"""Recover a pinhole camera above a flat road, in camera coordinates.

Image coordinates are continuous, with the first pixel centre at (0.5, 0.5).
Line equations use the image centre as their origin. World units come only
from the supplied distance between neighbouring lane-marking centres.
"""

from dataclasses import dataclass
from itertools import combinations

import numpy as np


class InsufficientEvidence(ValueError):
    """The measurements cannot support this particular camera model."""


def _unit(vector):
    length = np.linalg.norm(vector)
    if not np.isfinite(length) or length < 1e-10:
        raise InsufficientEvidence("Undefined direction")
    return vector / length


@dataclass(frozen=True)
class Camera:
    width: int
    height: int
    focal_px: float
    up: np.ndarray
    height_m: float

    def intersect(self, pixels, above_road_m=0.0):
        """Intersect pixel rays with a horizontal plane. Return camera XYZ in m."""
        uv = np.asarray(pixels, dtype=float)
        if uv.shape[-1:] != (2,) or not np.isfinite(uv).all():
            raise ValueError("Expected finite pixel coordinates (..., 2)")
        if not np.isfinite(above_road_m) or above_road_m >= self.height_m:
            raise ValueError("Target plane must be below the camera")
        xy = (uv - [self.width / 2, self.height / 2]) / self.focal_px
        rays = np.concatenate((xy, np.ones(xy.shape[:-1] + (1,))), axis=-1)
        cosine = -rays @ self.up
        if np.any(cosine <= 1e-6):
            raise InsufficientEvidence("A ray is at or above the horizon")
        depth = (self.height_m - above_road_m) / cosine
        return rays * depth[..., None]

    def project(self, xyz):
        """Project visible camera-frame points (right, down, forward) to pixels."""
        points = np.asarray(xyz, dtype=float)
        if points.shape[-1:] != (3,) or not np.isfinite(points).all():
            raise ValueError("Expected finite camera coordinates (..., 3)")
        if np.any(points[..., 2] <= 0):
            raise ValueError("A point is behind the camera")
        return self.focal_px * points[..., :2] / points[..., 2:] + [self.width / 2, self.height / 2]


def horizon(lanes, width):
    """Image horizon for three consecutive parallel, equally spaced lines.

    Each row is (slope, intercept) in centred coordinates. Parallel world
    lines meet at one image point. Their equal spacing fixes the remaining
    degree of freedom of the horizon by the projective cross-ratio.
    """
    pair = np.asarray(lanes, dtype=float)
    if pair.shape != (3, 2) or not np.isfinite(pair).all():
        raise ValueError("Expected three finite lane lines (slope, intercept)")
    slopes, offsets = pair[np.argsort(pair[:, 1])].T
    first, second = np.diff(offsets)
    denominator = first * offsets[2] - second * offsets[0]
    if min(first, second) < 0.005 * width or abs(denominator) < 1e-7:
        raise InsufficientEvidence("Degenerate lane spacing")
    hy = (second - first) / denominator
    gradient, intercept = np.polyfit(offsets, slopes, 1)
    miss = np.max(np.abs(slopes - gradient * offsets - intercept))
    if miss * width / 2 > 0.5:
        raise InsufficientEvidence("Lane lines do not have a common vanishing point")
    return np.array([gradient - intercept * hy, hy, 1.0])


def vertical_votes(line, uprights):
    """Return horizontal position and focal estimate for each usable upright.

    If the horizon is l=(hx,hy,1), the upright vanishing point is
    K K^T l=(f^2 hx,f^2 hy,1). Substitution into each pole line gives f^2.
    """
    votes = []
    for x, y, nx, ny in uprights:
        normal = _unit(np.array([nx, ny], dtype=float))
        point = np.array([x, y], dtype=float)
        denominator = normal @ line[:2]
        if abs(denominator) < 1e-9:
            continue
        offset = normal @ point
        squared = offset / denominator
        # A shaft through the image centre cannot distinguish focal lengths.
        baseline = np.linalg.norm(squared * line[:2] - point)
        if abs(offset) <= 0.1 * baseline:
            continue
        if squared > 0:
            votes.append((x, np.sqrt(squared)))
    return votes


def focal_from_verticals(line, uprights, width):
    """Estimate focal length using independent verticals on both sides."""
    votes = [(x, f) for x, f in vertical_votes(line, uprights) if 0.2 * width < f < 1.3 * width]

    # A single shaft, or both edges of that shaft, is insufficient.
    pairs = [
        (a, b)
        for a, b in combinations(votes, 2)
        if abs(a[0] - b[0]) > 0.30 * width and a[0] * b[0] < 0 and abs(a[1] - b[1]) < width * 0.002
    ]
    if not pairs:
        raise InsufficientEvidence("No pair of separated, consistent uprights")
    votes = sorted({item for pair in pairs for item in pair})
    supported = [f for _, f in votes]
    if np.ptp(supported) >= width * 0.002:
        raise InsufficientEvidence("Different pairs support incompatible focal lengths")
    return float(np.median(supported)), votes


def calibrate(size, lanes, uprights, lane_width_m):
    """Return a camera estimate and the evidence used for its metric scale."""
    width, height = size
    if width <= 0 or height <= 0 or not np.isfinite(lane_width_m) or lane_width_m <= 0:
        raise ValueError("Positive image dimensions and a positive metric prior required")
    line = horizon(lanes, width)
    focal, votes = focal_from_verticals(line, uprights, width)
    up = -_unit(line * [focal, focal, 1.0])

    # Back-project the lines with a temporary camera height of one metre.
    unit_camera = Camera(width, height, focal, up, 1.0)
    abscissae = np.array([-width / 6, 0.0, width / 6])
    strips = []
    for slope, intercept in sorted(lanes, key=lambda pair: pair[1]):
        pixels = np.column_stack(
            (
                abscissae + width / 2,
                slope * abscissae + intercept + height / 2,
            )
        )
        strips.append(unit_camera.intersect(pixels))
    strips = np.asarray(strips)
    direction = _unit(np.mean(strips[:, 2] - strips[:, 0], axis=0))
    across = _unit(np.cross(up, direction))
    signed = strips @ across
    gaps = np.abs(np.diff(signed[:, 1]))
    spacing = float(np.mean(gaps))
    if spacing < 1e-8 or np.ptp(gaps) > 0.015 * spacing:
        raise InsufficientEvidence("Projected lane spacings disagree")
    if np.max(np.ptp(signed, axis=1)) > 0.015 * spacing:
        raise InsufficientEvidence("Projected lane lines diverge")
    camera = Camera(width, height, focal, up, lane_width_m / spacing)
    evidence = {
        "horizon": line.tolist(),
        "focal_votes_px": [float(f) for _, f in votes],
        "height_in_lane_widths": 1 / spacing,
    }
    return camera, evidence
