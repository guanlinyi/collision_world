"""Run the independent estimator, then show the optional supplement separately."""

import argparse
import json
from pathlib import Path

if __package__:
    from .motion import decide, estimate
else:
    from motion import decide, estimate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--history", action="store_true", help="Show how later measurements change support"
    )
    args = parser.parse_args()
    samples = json.loads(Path(__file__).with_name("observations.json").read_text(encoding="utf-8"))
    print("First contact relative to launch (20 Hz)")
    print("sample        best   nearest   support   candidate   reason")
    for name, observation in samples.items():
        result = estimate(observation)
        print(
            f"{name:13} {result.best:6} {result.nearest:9} {result.support:.6f}  "
            f"{result.candidate:11} {result.reason}"
        )
        if args.history:
            print(
                "  "
                + "  ".join(
                    f"t={row.through}: {row.best} ({row.support:.3f})" for row in result.history
                )
            )

    # Archived original decisions are inputs to the supplement only.
    print("\nOriginal conditional decision -> after optional supplement")
    for name, previous, status in [
        ("micro_1", "clear", "supported"),
        ("micro_2", "unknown", "competing explanations"),
        ("review_AH", "unknown", "supported"),
        ("transfer_AJ", "unknown", "supported"),
    ]:
        answer = decide(samples[name], previous, status)
        print(f"{name:13} {previous} -> {answer}")


if __name__ == "__main__":
    main()
