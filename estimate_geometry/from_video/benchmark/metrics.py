"""Score two oriented 3D boxes and a first-contact prediction at native frame rate."""

from math import atan2, cos, degrees, dist, isfinite, sin

FRAME_COUNT = 100
SAMPLE_COUNT = 21
LIMITS = {
    "road_cm": 5.0,
    "camera_cm": 5.0,
    "depth_cm": 5.0,
    "relative_cm": 5.0,
    "sides_cm": 5.0,
    "heading_deg": 2.0,
}
POLICIES = ("initial", "ground", "conditional", "conservative")


def check_step(step):
    if type(step) is not int or not 0 <= step < FRAME_COUNT:
        raise ValueError(f"Invalid native step {step!r}")
    return step


def _vector(values, n):
    if len(values) != n or any(type(v) not in (int, float) or not isfinite(v) for v in values):
        raise ValueError(f"Expected {n} finite numbers")
    return values


def _heading(car):
    x, y = _vector(car["forward_xy"], 2)
    if x * x + y * y < 1e-10:
        raise ValueError("No heading on the road plane")
    return atan2(y, x)


def _extents(car, angle):
    """Front/back and left/right limits in the reference vehicle's frame."""
    corners = car["corners_m"]
    if len(corners) != 8:
        raise ValueError("Each physical box needs eight 3D corners")
    c, s = cos(angle), sin(angle)
    along, across = [], []
    for corner in corners:
        x, y, _ = _vector(corner, 3)
        along.append(c * x + s * y)
        across.append(-s * x + c * y)
    return min(along), max(along), min(across), max(across)


def _difference_cm(estimate, reference):
    return [100 * (p - q) for p, q in zip(estimate, reference, strict=True)]


def car_error(estimate, reference):
    """Signed components are estimate minus reference."""
    heading = _heading(reference)
    diff = _heading(estimate) - heading
    xyz = _difference_cm(_vector(estimate["camera_m"], 3), _vector(reference["camera_m"], 3))
    sides = _difference_cm(_extents(estimate, heading), _extents(reference, heading))
    return {
        "road_cm": 100 * dist(_vector(estimate["road_m"], 3), _vector(reference["road_m"], 3)),
        "camera_cm": dist(xyz, (0, 0, 0)),
        "depth_cm": abs(xyz[2]),
        "sides_cm": max(map(abs, sides)),
        "heading_deg": abs(degrees(atan2(sin(diff), cos(diff)))),
        "signed_camera_cm": xyz,
        "signed_sides_cm": sides,
    }


def frame_error(frame):
    """The two-car error is the error of the displacement vector, in camera axes."""
    if len(frame["estimate"]) != 2 or len(frame["reference"]) != 2:
        raise ValueError("Both vehicles must be present")
    a, b = (car_error(p, q) for p, q in zip(frame["estimate"], frame["reference"], strict=True))
    errors = {key: max(a[key], b[key]) for key in LIMITS if key != "relative_cm"}
    errors["relative_cm"] = dist(a["signed_camera_cm"], b["signed_camera_cm"])
    if not all(map(isfinite, errors.values())):
        raise ValueError("Non-finite metric")
    return {"step": check_step(frame["step"]), "errors": errors, "cars": [a, b]}


def _decision(value):
    if value in ("clear", "unknown"):
        return value
    return check_step(value)


def score_film(film, method, policy="conditional"):
    """Compute geometry and event success independently. Missing evidence stays in the count."""
    if policy not in POLICIES:
        raise ValueError(f"Unknown policy {policy}")
    label = film["first_contact"]
    target = check_step(film["closest_step"] if label is None else label)
    expected = "clear" if label is None else label
    run = film["runs"][method]
    if "failure" in run:
        if set(run) != {"failure"} or not run["failure"]:
            raise ValueError("A missing estimate must have only a reason")
        frames, decision = [], None
        event = "missing"
    else:
        frames = [frame_error(frame) for frame in run["frames"]]
        if not frames or len(frames) > SAMPLE_COUNT:
            raise ValueError("Expected one to 21 sampled steps")
        decision = _decision(run["decisions"][policy])
        event = (
            "unknown" if decision == "unknown" else "correct" if decision == expected else "wrong"
        )

    steps = [frame["step"] for frame in frames]
    if steps != sorted(set(steps)):
        raise ValueError("Sampled steps must be unique and increasing")
    peaks = {}
    for name in LIMITS:
        if frames:
            worst = max(frames, key=lambda row: row["errors"][name])
            peaks[name] = {"value": worst["errors"][name], "step": worst["step"]}
    ok = (
        len(steps) == SAMPLE_COUNT
        and target in steps
        and all(peaks[name]["value"] <= limit for name, limit in LIMITS.items())
    )
    return {
        "drive": film["drive"],
        "target": target,
        "covered": target in steps,
        "sample_count": len(steps),
        "expected": expected,
        "decision": decision,
        "event": event,
        "geometry": ok,
        "joint": ok and event == "correct",
        "peaks": peaks,
        "failure": run.get("failure"),
    }


def aggregate(results):
    """A drive passes only when every rendering of that same movement passes."""
    if not results:
        raise ValueError("No films to score")
    rows = list(results.values())
    drives = {}
    for row in rows:
        key = row["drive"]
        drives[key] = drives.get(key, True) and row["joint"]
    return {
        "films": len(rows),
        "geometry": sum(row["geometry"] for row in rows),
        "joint": sum(row["joint"] for row in rows),
        "drives": len(drives),
        "all_views": sum(drives.values()),
        **{
            name: sum(row["event"] == name for row in rows)
            for name in ("correct", "wrong", "unknown", "missing")
        },
    }
