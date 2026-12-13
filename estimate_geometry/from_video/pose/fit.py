"""Estimate two vehicle poses by projecting a known 3D envelope onto image silhouettes."""

from dataclasses import dataclass
from itertools import product

import numpy as np


def road_axes(camera, lanes):
    """Define forward as traffic toward image-right. The camera is above the origin."""
    if len(lanes) < 2:
        raise ValueError("Expected at least two lane lines")
    samples = []
    for slope, intercept in lanes:
        u = np.array([-camera.width / 5, camera.width / 5])
        v = slope * u + intercept
        a, b = camera.intersect(np.column_stack((u + camera.width / 2, v + camera.height / 2)))
        samples.append((b - a) / np.linalg.norm(b - a))
    forward = np.mean(samples, axis=0)
    forward /= np.linalg.norm(forward)
    return np.stack([forward, np.cross(forward, camera.up), camera.up])


def yaw_rotation(angle):
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]])


@dataclass(frozen=True)
class Pose:
    center_m: np.ndarray
    forward: np.ndarray
    box_m: np.ndarray
    yaw_deg: float
    median_residual_px: float


def fit(camera, axes, mask_hull, shape, box_only=False):
    """Fit road-plane translation and heading from the outer support of one mask."""
    hull = np.asarray(mask_hull, dtype=float)
    if hull.ndim != 2 or hull.shape[1] != 2 or len(hull) < 3 or not np.isfinite(hull).all():
        raise ValueError("Expected a finite 2D hull")
    size = np.array([camera.width, camera.height])
    if np.any(hull <= 1) or np.any(hull >= size - 1) or np.any(np.ptp(hull, axis=0) < 20):
        raise ValueError("Truncated or very small mask")
    half = np.asarray(shape["half_extents_m"], dtype=float)
    if half.shape != (3,) or not np.isfinite(half).all() or np.any(half <= 0):
        raise ValueError("Expected three finite, positive half-extents")
    box = np.asarray(list(product((-1, 1), repeat=3))) * half
    points = box if box_only else np.asarray(shape["support_m"], dtype=float)
    if points.ndim != 2 or points.shape[1] != 3 or len(points) < 4 or not np.isfinite(points).all():
        raise ValueError("A vehicle profile needs at least four finite 3D points")
    angles = np.linspace(0, 2 * np.pi, 72, endpoint=False)
    directions = np.stack([np.cos(angles), np.sin(angles)])
    measured = (hull @ directions).max(axis=0)
    origin = -camera.up * camera.height_m
    middle = (hull.max(axis=0) + hull.min(axis=0)) / 2
    seed = (camera.intersect(middle, half[2]) - origin) @ axes.T

    def transform(params):
        center = origin + np.array([params[0], params[1], half[2]]) @ axes
        return center, yaw_rotation(params[2]) @ axes

    def residual(params):
        center, frame = transform(params)
        projection = camera.project(points @ frame + center)
        return (projection @ directions).max(axis=0) - measured

    def optimize(start_angle):
        params = np.array([seed[0], seed[1], np.deg2rad(start_angle)])
        for _ in range(24):
            errors = residual(params)
            # Pseudo-Huber weights limit the influence of a stray mask corner.
            weight = (1 + (errors / 2.0) ** 2) ** -0.25
            delta = 1e-5
            jacobian = np.column_stack(
                [
                    (residual(params + step) - residual(params - step)) / (2 * delta)
                    for step in delta * np.eye(3)
                ]
            )
            update, _, rank, _ = np.linalg.lstsq(
                jacobian * weight[:, None], -errors * weight, rcond=None
            )
            if rank != 3:
                raise ValueError("Degenerate silhouette")
            params += update
            if np.linalg.norm(update) < 1e-7:
                break
        return np.hypot(2.0, residual(params)).mean(), params

    _, best = min((optimize(a) for a in (-6.0, 0.0, 6.0)), key=lambda pair: pair[0])
    center, frame = transform(best)
    return Pose(
        center,
        frame[0],
        box @ frame + center,
        float(np.degrees(best[2])),
        float(np.median(np.abs(residual(best)))),
    )
