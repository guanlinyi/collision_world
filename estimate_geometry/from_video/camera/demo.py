"""Estimate a camera from one road image. Reference values are opt-in."""

import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

if __package__:
    from .measure import measure
else:
    from measure import measure

SAMPLE = Path(__file__).with_name("road.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, default=SAMPLE)
    parser.add_argument("--lane-width", type=float, default=3.5, metavar="METRES")
    parser.add_argument("--pixel", nargs=2, type=float, metavar=("U", "V"))
    parser.add_argument(
        "--height",
        type=float,
        default=0.0,
        help="Height above the road of the point at --pixel, in metres",
    )
    parser.add_argument(
        "--check", action="store_true", help="Compare against the bundled frame after estimating"
    )
    args = parser.parse_args()

    # Read bytes so non-ASCII paths also work with OpenCV on Windows.
    data = args.image.read_bytes()
    gray = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_GRAYSCALE)
    if gray is None:
        parser.error("Cannot decode this image")
    if args.pixel is None and args.height != 0:
        parser.error("--height expects --pixel U V")
    try:
        camera, evidence = measure(gray, args.lane_width)
        report = {
            "input_size": [camera.width, camera.height],
            "lane_width_m": args.lane_width,
            "focal_px": camera.focal_px,
            "camera_height_m": camera.height_m,
            "up_in_camera": camera.up.tolist(),
            "height_in_lane_widths": evidence["height_in_lane_widths"],
            "focal_votes_px": evidence["focal_votes_px"],
        }
        if args.pixel is not None:
            point = camera.intersect(args.pixel, args.height)
            report["point_m"] = point.tolist()
            report["above_road_m"] = args.height
    except ValueError as error:
        parser.error(str(error))

    if args.check:
        reference = json.loads(SAMPLE.with_name("reference.json").read_bytes())
        if hashlib.sha256(data).hexdigest() != reference["grayscale_sha256"]:
            parser.error("--check is available for the bundled image only")
        up = np.array(reference["up"])
        cosine = camera.up @ up / np.linalg.norm(up)
        report["check"] = {
            "focal_error_px": camera.focal_px - reference["focal_px"],
            "height_error_cm": 100 * (camera.height_m - reference["height_m"]),
            "up_error_deg": float(np.degrees(np.arccos(np.clip(cosine, -1, 1)))),
        }
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
