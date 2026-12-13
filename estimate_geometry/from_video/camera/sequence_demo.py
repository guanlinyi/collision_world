"""Recover a lens and a sequence of camera heights from saved line readings."""

import argparse
import json
from pathlib import Path

from .sequence import estimate

HERE = Path(__file__).resolve().parent


def main():
    observations = json.loads((HERE / "line_tracks.json").read_bytes())
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--clip", type=str.upper, choices=list(observations))
    parser.add_argument("--lane-width", type=float, default=3.5, metavar="METRES")
    parser.add_argument("--check", action="store_true", help="Open references after prediction")
    args = parser.parse_args()
    codes = [args.clip] if args.clip else observations
    results = {k: estimate(observations[k], args.lane_width) for k in codes}
    truth = json.loads((HERE / "track_reference.json").read_bytes()) if args.check else None
    for code, cameras in results.items():
        focal = next(iter(cameras.values())).focal_px
        message = f"{code}   frames={len(cameras)}   f={focal:.3f} px"
        if truth:
            ref = truth[code]
            heights = {int(i): row["height_m"] for i, row in ref["frames"].items()}
            worst = max(abs(c.height_m - heights[i]) for i, c in cameras.items())
            message += (
                f"   focal error={focal - ref['focal_px']:+.3f} px"
                f"   max height error={100 * worst:.3f} cm"
            )
        print(message)
        if args.clip:
            for step, camera in cameras.items():
                print(f"  frame {step:02}   height={camera.height_m:.5f} m")


if __name__ == "__main__":
    main()
