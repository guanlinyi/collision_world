"""Pixel measurements for near-sideways, high-resolution views of a straight road."""

from itertools import combinations

import cv2
import numpy as np

if __package__:
    from .geometry import InsufficientEvidence, calibrate
else:
    from geometry import InsufficientEvidence, calibrate


def dash_centres(gray):
    """Find elongated bright components after removing slowly varying asphalt."""
    top_hat = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, np.ones((25, 1), np.uint8))
    contours, _ = cv2.findContours(
        (top_hat > 35).astype("uint8"), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    candidates = []
    for contour in contours:
        if len(contour) < 5:
            continue
        (x, y), (w, h), angle = cv2.minAreaRect(contour)
        if w < h:
            w, h = h, w
            angle -= 90
        if (
            55 < w < 205
            and 2 < h < 14
            and abs(angle) < 25
            and cv2.contourArea(contour) > 0.52 * w * h
        ):
            candidates.append((x + 0.5, y + 0.5, w, angle))
    return np.asarray(sorted(candidates)).reshape(-1, 4)


def refine_stripe(gray, slope, intercept):
    """Refit the middle of the paint across multiple dashes, ignoring gaps."""
    height, width = gray.shape
    x = np.arange(width)
    u = x + 0.5 - width / 2
    step = np.arange(-15, 16)
    for _ in range(2):
        guess = np.rint(slope * u + intercept + height / 2 - 0.5).astype(int)
        y = guess[None, :] + step[:, None]
        samples = gray[np.clip(y, 0, height - 1), x].astype(float)
        outside = samples[np.abs(step) > 10]
        background = np.median(outside, axis=0)
        bright = samples > background + 25
        count = bright.sum(axis=0)
        first = np.argmax(bright, axis=0)
        last = len(step) - 1 - np.argmax(bright[::-1], axis=0)
        usable = (
            (guess > 16)
            & (guess < height - 16)
            & (outside.std(axis=0) < 8)
            & (count >= 3)
            & (count <= 12)
            & (count == last - first + 1)
            & (first > 2)
            & (last < len(step) - 3)
        )
        centre = guess + 0.5 - height / 2 + (first + last) / 2 - 15
        for limit in (4.0, 1.1, 0.65):
            keep = usable & (np.abs(centre - slope * u - intercept) < limit)
            if keep.sum() < 180 or np.ptp(u[keep]) < 1600:
                return None
            slope, intercept = np.polyfit(u[keep], centre[keep], 1)
    return float(slope), float(intercept)


def lane_lines(gray):
    """Use neighbouring dash pairs to seed a line, then measure it on pixels."""
    points = dash_centres(gray)
    xy = points[:, :2] - np.array(gray.shape[::-1]) / 2
    lines = []
    for i, j in combinations(range(len(points)), 2):
        a, b = points[i], points[j]
        dx, dy = xy[j] - xy[i]
        spacing = np.hypot(dx, dy) / np.sqrt(a[2] * b[2])
        angle = np.degrees(np.arctan2(dy, dx))
        if not (2.85 < spacing < 4.15 and abs(angle - a[3]) < 1.1):
            continue
        if not (abs(angle - b[3]) < 1.1 and 0.8 < a[2] / b[2] < 1.25):
            continue
        m = dy / dx
        offset = xy[i, 1] - m * xy[i, 0]
        near = np.abs(xy[:, 1] - m * xy[:, 0] - offset) < 3.0
        if near.sum() >= 3:
            m, offset = np.polyfit(xy[near, 0], xy[near, 1], 1)
        if any(abs(offset - y) < 3 and abs(m - slope) < 0.004 for slope, y in lines):
            continue
        fitted = refine_stripe(gray, m, offset)
        if fitted and all(abs(fitted[1] - y) > 3 for _, y in lines):
            lines.append(fitted)
    return sorted(lines, key=lambda row: row[1])


def _edge_position(slopes, indices, offsets):
    """Subpixel centroid of the local squared derivative."""
    columns = np.clip(indices[:, None] + np.arange(-4, 5), 0, slopes.shape[1] - 1)
    weights = np.take_along_axis(slopes, columns, axis=1) ** 2
    return (weights * offsets[columns + 2]).sum(axis=1) / (weights.sum(axis=1) + 1e-9)


def _shaft(gray, endpoints):
    """Find two opposite edges of a dark shaft and fit the line between them."""
    top, bottom = endpoints[np.argsort(endpoints[:, 1])]
    centre = (top + bottom) / 2
    tangent = (bottom - top) / np.linalg.norm(bottom - top)
    normal = tangent[::-1] * [1, -1]
    along = np.arange(-780, 781)
    across = np.arange(-24, 24.01, 0.25)
    axis = centre + along[:, None] * tangent
    grid = axis[:, None, :] + across[None, :, None] * normal - 0.5
    values = cv2.remap(
        gray, grid.astype("float32"), None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
    ).astype(float)
    slope = values[:, 4:] - values[:, :-4]
    left = _edge_position(slope, slope.argmin(axis=1), across)
    right = _edge_position(slope, slope.argmax(axis=1), across)
    mid = (left + right) / 2
    interior = ((axis > 26) & (axis < np.array(gray.shape[::-1]) - 26)).all(axis=1)
    valid = (
        interior
        & (right - left > 2)
        & (right - left < 20)
        & (abs(mid) < 13)
        & (slope.min(axis=1) < -12)
        & (slope.max(axis=1) > 12)
    )
    indices = np.flatnonzero(valid)
    runs = np.split(indices, np.flatnonzero(np.diff(indices) > 15) + 1)
    runs = [r for r in runs if len(r) > 155 and np.min(abs(along[r])) < 35]
    if not runs:
        return None
    keep = max(runs, key=len)
    for tolerance in (2.0, 1.0, 0.6, 0.45):
        m, offset = np.polyfit(along[keep], mid[keep], 1)
        residual = np.abs(mid[keep] - m * along[keep] - offset)
        keep = keep[residual < tolerance]
        if len(keep) < 155:
            return None
    if np.ptp(along[keep]) < 220 or len(keep) < 0.6 * np.ptp(along[keep]):
        return None
    point = centre + offset * normal - np.array(gray.shape[::-1]) / 2
    direction = tangent + m * normal
    line_normal = direction[::-1] * [1, -1] / np.linalg.norm(direction)
    return len(keep), point, line_normal


def upright_lines(gray):
    """Keep one observation per shaft, even if both edges were detected."""
    raw = cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD).detect(gray)[0]
    if raw is None:
        return []
    candidates = []
    for segment in raw.reshape(-1, 2, 2) + 0.5:
        vector = segment[1] - segment[0]
        length = np.linalg.norm(vector)
        if length < 140 or abs(vector[1]) < length * 0.5:
            continue
        result = _shaft(gray, segment)
        if result:
            candidates.append(result)
    distinct = []
    for _, p, normal in sorted(candidates, key=lambda item: -item[0]):
        if all(abs((p - q) @ n) > 25 for q, n in distinct):
            distinct.append((p, normal))
    return [[float(v) for v in (*p, *n)] for p, n in distinct]


def measure(gray, lane_width_m):
    """Run the restricted detector. Never substitute a default calibration."""
    if gray.shape != (2160, 3840) or gray.dtype != np.uint8:
        raise ValueError("This detector expects a 3840 x 2160 grayscale image")
    lanes = lane_lines(gray)
    if len(lanes) != 3:
        raise InsufficientEvidence(f"Expected exactly three dashed rows, found {len(lanes)}")
    poles = upright_lines(gray)
    camera, evidence = calibrate(gray.shape[::-1], lanes, poles, lane_width_m)
    return camera, dict(evidence, lanes=lanes, upright_candidates=poles)
