"""Estimate one lens and per-frame road heights from cached image lines.

This branch uses two consecutive dashed rows bracketed by solid lines. Inputs
use full-resolution (3840 x 2160) pixels relative to the image centre.
"""

from collections.abc import Sequence

import numpy as np

from .geometry import Camera, InsufficientEvidence, _unit, vertical_votes


def _horizon(lines):
    """Fit b(i) = (a + s*i)/(1 + r*i) for equally spaced road markings."""
    slopes, offsets = lines.T
    gaps = np.diff(offsets)
    if (
        gaps.min() < 45
        or gaps.max() > 410
        or np.any(np.diff(gaps) <= 0)
        or np.any(gaps[1:] > 1.8 * gaps[:-1])
    ):
        raise InsufficientEvidence("Projected lane widths disagree")
    idx = np.arange(4)
    design = np.column_stack([np.ones(4), idx, -idx * offsets])
    weights = np.ones(4)
    for _ in range(2):
        (a, s, r), _, rank, _ = np.linalg.lstsq(
            design * weights[:, None], offsets * weights, rcond=None
        )
        denominator = 1 + r * idx
        if rank < 3 or abs(s) < 1e-10 or np.min(denominator) <= 0:
            raise InsufficientEvidence("Ill-conditioned road projection")
        weights = 1.0 / denominator
    hy = -r / s
    k, m = np.polyfit(offsets, slopes, 1)
    # Residuals at the image centre and left/right borders, in 4K pixels.
    centre = np.max(abs((a + s * idx) * weights - offsets))
    edge = 1920 * np.max(abs(slopes - m - k * offsets))
    if not (0 < hy < 0.002 and centre < 0.10 and edge < 0.12):
        raise InsufficientEvidence("Inconsistent perspective")
    return np.array([k - m * hy, hy, 1.0])


def find_rows(lines):
    """Find four adjacent strokes below the image centre. Do not skip a row."""
    lower = sorted((q for q in lines if q[2] >= 0), key=lambda q: q[2])
    valid = []
    for i in range(len(lower) - 3):
        group = lower[i : i + 4]
        if [q[0] for q in group] != ["solid", "dash", "dash", "solid"]:
            continue
        pair = np.array([q[1:] for q in group], dtype=float)
        if pair.shape != (4, 2) or not np.isfinite(pair).all():
            raise ValueError("Expected four finite slope/intercept pairs")
        try:
            valid.append((_horizon(pair), pair))
        except InsufficientEvidence:
            continue
    if len(valid) != 1:
        raise InsufficientEvidence("Expected one consistent solid/dash/dash/solid group")
    return valid[0]


def _width(camera, lines):
    """Measure spacing on a unit-height road, rejecting skew and unequal widths."""
    x = np.array([-630.0, 0.0, 630.0])
    projected = np.array(
        [camera.intersect(np.column_stack([x + 1920, m * x + b + 1080])) for m, b in lines]
    )
    directions = [_unit(r[2] - r[0]) for r in projected]
    across = _unit(np.cross(camera.up, _unit(np.median(directions, axis=0))))
    lateral = projected @ across
    gaps = abs(np.diff(lateral[:, 1]))
    spacing = float(np.median(gaps))
    error = max(np.ptp(gaps), np.ptp(lateral, axis=1).max())
    if spacing <= 0 or error >= 0.015 * spacing:
        raise InsufficientEvidence("Triplet fails the metric spacing check")
    return spacing


def estimate(frames: Sequence[dict], lane_width_m=3.5) -> dict[int, Camera]:
    """Use only image lines, pole axes, relative visual rotations and lane spacing.

    The numeric demo requires a complete sequence of visible four-line groups.
    A missing group raises InsufficientEvidence instead of filling a camera.
    """
    if not np.isfinite(lane_width_m) or lane_width_m <= 0:
        raise ValueError("Positive lane width required")
    steps = [row["step"] for row in frames]
    if steps != sorted(set(steps)) or not all(type(i) is int and i >= 0 for i in steps):
        raise ValueError("Expected unique increasing frame indices")
    focals, observations = [], []
    for frame in frames:
        horizon, _ = find_rows(frame["lines"])
        votes = [f for _, f in vertical_votes(horizon, frame["poles"]) if 900 < f < 3750]
        if votes:
            focals.append(float(np.median(votes)))
        rotation = np.asarray(frame["rotation"], dtype=float)
        if (
            rotation.shape != (3, 3)
            or not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-5)
            or np.linalg.det(rotation) < 0
        ):
            raise ValueError("Expected a relative camera rotation")
        observations.append((horizon, rotation))
    if len(focals) < 6:
        raise InsufficientEvidence("Need uprights in at least six frames")
    focal = float(np.median(focals))
    if np.median(abs(np.array(focals) - focal)) > 0.005 * focal:
        raise InsufficientEvidence("Focal estimates disagree")
    # Express all road normals in the first camera and check temporal consistency.
    scale = np.array([focal, focal, 1.0])
    aligned = np.stack([-rotation.T @ _unit(h * scale) for h, rotation in observations])
    common = _unit(np.median(aligned, axis=0))
    deviation = np.degrees(np.median(np.linalg.norm(aligned - common, axis=1)))
    if deviation > 0.1:
        raise InsufficientEvidence("Road normals disagree across frames")

    cameras = {}
    for row, (h, _) in zip(frames, observations, strict=True):
        # Preserve the independently decoded luminance readings used for height.
        line, group = find_rows(row.get("scale_lines", row["lines"]))
        up = -_unit(scale * line)
        if np.linalg.norm(up + _unit(scale * h)) > 0.01:
            raise InsufficientEvidence("Road orientation changed between measurements")
        unit_camera = Camera(3840, 2160, focal, up, 1.0)
        heights = [lane_width_m / _width(unit_camera, group[i : i + 3]) for i in range(2)]
        cameras[row["step"]] = Camera(3840, 2160, focal, up, float(np.median(heights)))
    return cameras
