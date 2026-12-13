"""Estimate first contact from short longitudinal motion and later displacements.

The reference bank covers one family of 20 Hz CARLA approaches. All phases are
relative to a visually detected launch. No sample names or event labels as input.
"""

from dataclasses import dataclass, replace
from functools import lru_cache
from math import comb
from pathlib import Path

import numpy as np

LABELS = ("clear", "+2", "+3")
FIRST_STEPS = (0, 2, 3)
UNKNOWN = "unknown"
LATE = ((10, 14, 28, 52), (11, 15, 29, 53), (13, 27, 51))
PHASES = (*range(7), 10, 11, 13, 14, 15, 27, 28, 29, 51, 52, 53)
# [rear, front] at approach and at launch, in cm per step.
REFERENCE = np.array(
    [30.567825454481103, 17.78720238295558, 30.592804764177465, 19.536538095986298]
)
TOLERANCE = np.array(
    [0.39616568688700227, 0.3555316092553653, 0.5756727224025013, 0.42204779489149047]
)
GAP_BUDGET_CM = 6.087932119624297


@dataclass(frozen=True)
class Checkpoint:
    """Leading hypothesis using measurements through one relative step."""

    through: int
    best: str
    support: float


@dataclass(frozen=True)
class Evidence:
    candidate: str
    reason: str
    best: str = ""
    nearest: str = ""
    support: float = 0.0
    analytic_support: float = 0.0
    rms: float | None = None
    history: tuple[Checkpoint, ...] = ()


def _chord(positions):
    """Subtract the line between the first and last positions, in mm."""
    return (
        positions[:, 1:-1]
        - positions[:, :1]
        - (positions[:, -1:] - positions[:, :1]) * (np.arange(1, 7) / 7)
    )


# Invert second differences with both endpoints fixed to zero. The same
# transformation propagates the empirical lag covariance to all six positions.
D2 = np.diag(np.ones(5), 1) + np.diag(np.ones(5), -1) - 2 * np.eye(6)
INTEGRATE = np.linalg.inv(D2)
LAGS = np.array(
    [
        1.854907456928,
        -0.787990445704,
        -0.063682510481,
        0.039518344300,
        0.082327219018,
        -0.241057050145,
    ]
)
EARLY_COV = INTEGRATE @ LAGS[np.abs(np.subtract.outer(range(6), range(6)))] @ INTEGRATE.T


def _late_covariance(steps):
    # Local noise, shared reference position and correlated scale drift, in cm².
    local = np.diag(np.array([0.12070027834, 0.20962460645]) + 0.65**2)
    common = np.array(
        [[0.40872720247, 0.08488424634], [0.08488424634, 0.14193905005]]
    ) + 0.28**2 * np.eye(2)
    time = np.array(steps) / 50
    count = len(steps)
    return (
        np.kron(np.eye(count), local)
        + np.kron(np.ones((count, count)), common)
        + np.kron(np.outer(time, time), np.diag([0.45**2, 0.9**2]))
    )


@lru_cache(maxsize=1)
def _bank():
    fields = ["profile", "first", "control"] + [
        f"{car}_{phase}_cm" for phase in PHASES for car in ("rear", "front")
    ]
    with Path(__file__).with_name("responses.csv").open(encoding="utf-8") as stream:
        if stream.readline().strip().split(",") != fields:
            raise ValueError("Unexpected reference sample times")
        rows = np.loadtxt(stream, delimiter=",")
    profile, first, control = rows[:, :3].T
    left = np.flatnonzero(np.diff(profile) == 0)
    widths = control[left + 1] - control[left]
    if (
        np.any(widths <= 0)
        or np.any(first[left] != first[left + 1])
        or set(first[left]) != set(FIRST_STEPS)
        or not np.isfinite(rows).all()
    ):
        raise ValueError("Invalid reference segment")
    positions = rows[:, 3:].reshape(len(rows), len(PHASES), 2)
    relative_mm = 10 * (positions[:, :7, 1] - positions[:, :7, 0])
    early = _chord(np.column_stack([np.zeros(len(rows)), relative_mm]))
    return early, positions, left, widths, first[left]


def _whiten(error, covariance):
    return np.linalg.solve(np.linalg.cholesky(covariance), error.T).T


def _integral(center, scale, base, residual_count):
    """Independent check of the 64-midpoint integral, up to a common factor.

    With n residuals, substitute q=(1+x/sqrt(1+x²))/2 into the kernel
    (1+x²)^(-(n+5)/2). This yields Beta(n/2+2, n/2+2), computed by a
    finite binomial sum. Reflect positive intervals to avoid cancellation.
    """

    order = residual_count // 2 + 2
    degree = 2 * order - 1

    def cdf(x):
        q = (1 + x / np.hypot(1, x)) / 2
        return sum(
            comb(degree, k) * q**k * (1 - q) ** (degree - k) for k in range(order, degree + 1)
        )

    lo = -center / scale
    hi = (1 - center) / scale
    mass = np.where(lo > 0, cdf(-lo) - cdf(-hi), cdf(hi) - cdf(lo))
    return (base / 5) ** (-(residual_count + 5) / 2) * scale * mass


def _rank(mass, widths, first):
    density = np.array(
        [np.average(mass[first == k], weights=widths[first == k]) for k in FIRST_STEPS]
    )

    def weights(clear_prior):
        contact_prior = (1 - clear_prior) / 2
        weighted = density * [clear_prior, contact_prior, contact_prior]
        return weighted / weighted.sum()

    best = int(weights(0.5).argmax())
    return LABELS[best], float(min(weights(p)[best] for p in (0.2, 0.8)))


def _history(origin, direction, steps, widths, first):
    """Recompute each prefix once. Shared observations must not be counted twice."""
    grid = (np.arange(64) + 0.5) / 64
    for index, step in enumerate((6, *steps)):
        # The Cholesky solve is lower triangular, so earlier rows are causal
        # within the supplied measurement vector, even with correlated errors.
        n = 6 + 2 * index
        start, delta = origin[:, :n], direction[:, :n]
        distance = (
            np.sum(start**2, axis=1)[:, None]
            + 2 * np.sum(start * delta, axis=1)[:, None] * grid
            + np.sum(delta**2, axis=1)[:, None] * grid**2
        )
        log_weight = -0.5 * (n + 5) * np.log1p(np.maximum(distance, 0.0) / 5.0)
        mass = np.exp(log_weight - log_weight.max()).mean(axis=1)
        best, support = _rank(mass, widths, first)
        yield Checkpoint(step, best, support)


def _fit(observed, steps, late_cm):
    early, positions, left, widths, first = _bank()
    expected = positions[:, [PHASES.index(t) for t in steps]]
    corrected = late_cm - [-0.15435256395, 0.45564724904]
    late_error = (expected - corrected).reshape(len(early), 2 * len(steps))
    error = np.column_stack(
        [_whiten(early - observed, EARLY_COV), _whiten(late_error, _late_covariance(steps))]
    )

    # Linear interpolation between adjacent actions within one profile.
    origin = error[left]
    direction = error[left + 1] - origin
    length2 = np.sum(direction**2, axis=1)
    center = -np.sum(origin * direction, axis=1) / length2
    base = 5 + np.sum((origin + center[:, None] * direction) ** 2, axis=1)
    scale = np.sqrt(base / length2)
    history = tuple(_history(origin, direction, steps, widths, first))
    best, support = history[-1].best, history[-1].support
    check, exact = _rank(_integral(center, scale, base, error.shape[1]), widths, first)

    # Nearest individual trajectory can disagree with integrated class support.
    closest = origin + np.clip(center, 0, 1)[:, None] * direction
    rms = np.sqrt(np.mean(closest**2, axis=1))
    winner = first[rms.argmin()]
    nearest = LABELS[FIRST_STEPS.index(winner)]
    best_rms = float(rms[first == FIRST_STEPS[LABELS.index(best)]].min())
    reason = "supported"
    if best_rms > 1.8:
        reason = "poor trajectory fit"
    elif best != nearest or support < 0.8:
        reason = "competing explanations"
    elif best != check or exact < 0.8:
        reason = "integration disagreement"
    return Evidence(
        best if reason == "supported" else UNKNOWN,
        reason,
        best,
        nearest,
        support,
        exact,
        best_rms,
        history,
    )


def _array(values, shape):
    a = np.asarray(values, dtype=float)
    if a.shape != shape or not np.isfinite(a).all():
        raise ValueError("Missing or invalid measurements")
    return a


def estimate(observation: dict) -> Evidence:
    """Return independent evidence from a single complete observation packet."""
    try:
        speeds = _array([observation["before_cm"], observation["launch_cm"]], (2, 2))
        if np.any(np.abs(speeds.ravel() - REFERENCE) > TOLERANCE):
            return Evidence(UNKNOWN, "incompatible approach")
        yaw, lateral = _array([observation["yaw_deg"], observation["lateral_cm"]], (2,))
        if not (0 <= yaw <= 2 and 0 <= lateral <= 20):
            return Evidence(UNKNOWN, "outside motion family")
        steps = tuple(observation["late_steps"])
        if steps not in LATE or any(type(t) is not int for t in steps):
            return Evidence(UNKNOWN, "unsupported sample times")
        late = _array(observation["late_cm"], (len(steps), 2))
        if ("chords_mm" in observation) == ("second_differences_mm" in observation):
            return Evidence(UNKNOWN, "supply exactly one early observation")
        if "chords_mm" in observation:
            anchors = _array(observation["chords_mm"], (4, 6))
            early = np.median(anchors, axis=0)
        else:
            early = INTEGRATE @ _array(observation["second_differences_mm"], (6,))

    except (KeyError, TypeError, ValueError, OverflowError):
        return Evidence(UNKNOWN, "incomplete or invalid observation")

    result = _fit(early, steps, late)
    if result.candidate in ("+2", "+3"):
        try:
            window = observation["contact_window"][int(result.candidate) - 2]
            closing, gap = _array([window["closing_cm"], window["gap_lower_cm"]], (2,))
            plausible = closing > 0 and gap <= GAP_BUDGET_CM and window["body_pair"] is True
        except (KeyError, TypeError, ValueError, IndexError, OverflowError):
            plausible = False
        if not plausible:
            return replace(result, candidate=UNKNOWN, reason="no plausible body approach")
    return result


def decide(observation: dict, previous: str, motion_status: str) -> str:
    """Supplement only an undecided original result with eight-position evidence."""
    if previous != UNKNOWN or motion_status not in ("supported", "competing explanations"):
        return previous
    if not isinstance(observation, dict) or "chords_mm" not in observation:
        return previous
    return estimate(observation).candidate
