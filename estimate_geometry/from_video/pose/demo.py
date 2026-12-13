"""Fit two vehicles in a single photograph, then optionally evaluate against CARLA."""

import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

from ..camera.measure import measure
from .fit import fit, road_axes

HERE = Path(__file__).resolve().parent
PHOTO = HERE.parent / "camera" / "road.png"


def read_json(name):
    return json.loads((HERE / name).read_bytes())


def reconstruct():
    """Use image measurements and independent vehicle profiles. No reference poses."""
    data = PHOTO.read_bytes()
    observations = read_json("observations.json")
    if hashlib.sha256(data).hexdigest() != observations["image_sha256"]:
        raise ValueError("The supplied mask contours belong to a different image")
    gray = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
    camera, evidence = measure(gray, observations["lane_width_m"])
    axes = road_axes(camera, evidence["lanes"])
    shapes = read_json("vehicles.json")
    scale = np.array(gray.shape[::-1]) / observations["grid"]
    result = {}
    for method in ("box", "profile"):
        cars = []
        for vehicle in observations["vehicles"]:
            # Pixel centres use the same half-pixel convention on both grids.
            hull = np.asarray(vehicle["hull_px"]) * scale
            shape = shapes[vehicle["model"]]
            cars.append(fit(camera, axes, hull, shape, box_only=method == "box"))
        result[method] = cars
    return result


def compare(cars, reference):
    center = np.stack([car.center_m for car in cars])
    forward = np.stack([car.forward for car in cars])
    error = 100 * (center - reference["centers_m"])
    direction = np.array(reference["forward"], dtype=float)
    direction /= np.linalg.norm(direction, axis=1, keepdims=True)
    cosine = (forward * direction).sum(axis=1)
    return {
        "center_cm": np.linalg.norm(error, axis=1),
        "relative_cm": float(np.linalg.norm(error[1] - error[0])),
        "forward_deg": np.rad2deg(np.arccos(np.clip(cosine, -1.0, 1.0))),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Read reference poses after the fits")
    args = parser.parse_args()
    predictions = reconstruct()
    reference = read_json("reference.json") if args.check else None
    print("Camera frame in metres: right, down, forward. Two vehicles in order of travel.")
    for method, cars in predictions.items():
        print(f"\n{method}:")
        for label, car in zip(("rear ", "front"), cars, strict=True):
            print(
                f"  {label}  center={car.center_m.round(4)}  yaw={car.yaw_deg:7.3f} deg  "
                f"median silhouette residual={car.median_residual_px:.2f} px"
            )
        if reference:
            errors = compare(cars, reference)
            print(f"  Center errors (cm): {errors['center_cm'].round(2)}")
            print(f"  Relative vector error (cm): {errors['relative_cm']:.2f}")
            print(f"  3D forward errors (deg): {errors['forward_deg'].round(3)}")


if __name__ == "__main__":
    main()
