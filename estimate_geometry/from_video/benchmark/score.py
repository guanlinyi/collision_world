"""Recompute film and drive counts from recorded poses. Python 3.10+, standard library."""

import argparse
import gzip
import json
from hashlib import sha256
from pathlib import Path

if __package__:
    from .metrics import POLICIES, aggregate, frame_error, score_film
else:
    from metrics import POLICIES, aggregate, frame_error, score_film

DATA = Path(__file__).with_name("data")


def load_group(group, catalog):
    info = catalog[group]
    path = DATA / (group + ".json.gz")
    blob = path.read_bytes()
    if len(blob) != info["bytes"] or sha256(blob).hexdigest() != info["sha256"]:
        raise ValueError(f"Unexpected bytes in {path.name}")
    data = json.loads(gzip.decompress(blob))
    if data["schema"] != 1 or sorted(data["films"]) != info["films"]:
        raise ValueError(f"Unexpected schema or list of films in {group}")
    for film in data["films"].values():
        if set(film["runs"]) != set(info["methods"]):
            raise ValueError("A method is missing from a film")
    return data["films"]


def evaluate(films, method, policy):
    rows = {key: score_film(v, method, policy) for key, v in films.items()}
    return {"summary": aggregate(rows), "films": rows}


def describe(film, method, policy, step):
    result = score_film(film, method, policy)
    if step is not None:
        frames = {f["step"]: f for f in film["runs"][method].get("frames", [])}
        if step not in frames:
            raise ValueError(f"No pose for step {step}. Available steps: {sorted(frames)}")
        result["frame"] = frame_error(frames[step])
    return result


def print_table(results, policy):
    print(f"Policy: {policy}. Geometry, exact event and joint are counts of films.")
    print("group          method    films  geometry  exact  wrong  unknown  missing  joint  drives")
    for name, table in results.items():
        for method, result in table.items():
            d = result["summary"]
            print(
                f"{name:14} {method:9} {d['films']:5} {d['geometry']:9} {d['correct']:6}"
                f" {d['wrong']:6} {d['unknown']:8} {d['missing']:8} {d['joint']:6}"
                f"  {d['all_views']:3}/{d['drives']}"
            )
    print("Drives require all renderings to pass. Do not add groups with repeated drives.")


def print_case(results, code, policy):
    for group, methods in results.items():
        print(f"{group} / {code} / {policy}. Native steps are zero-based at 20 Hz.")
        for method, row in methods.items():
            if row["failure"]:
                print(f"{method:10} No pose ({row['failure']}). Joint fail.")
                continue
            status = "PASS" if row["joint"] else "FAIL"
            print(
                f"\n{method:10} {status}   event={row['decision']}   expected={row['expected']}"
                f"   target={row['target']}   covered={row['covered']}   samples={row['sample_count']}"
            )
            summary = "   ".join(
                f"{key}={item['value']:.3f}@{item['step']}" for key, item in row["peaks"].items()
            )
            print("  Peak error @ step")
            print(f"  {summary}")
            if "frame" in row:
                frame = row["frame"]
                print(
                    f"  Step {frame['step']}, relative vector error "
                    f"{frame['errors']['relative_cm']:.3f} cm"
                )
                for role, car in zip(("rear", "front"), frame["cars"], strict=True):
                    xyz = ", ".join(f"{v:+.3f}" for v in car["signed_camera_cm"])
                    print(
                        f"  {role:5}  centre {car['camera_cm']:.3f} cm"
                        f"  camera XYZ [{xyz}] cm"
                        f"  side {car['sides_cm']:.3f} cm  yaw {car['heading_deg']:.3f} deg"
                    )


def main():
    catalog = json.loads((DATA / "catalog.json").read_bytes())
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--group", choices=list(catalog), help="Limit the report to one cohort")
    parser.add_argument(
        "--method", choices=sorted({m for d in catalog.values() for m in d["methods"]})
    )
    parser.add_argument("--policy", choices=POLICIES, default="conditional")
    parser.add_argument("--case", type=str.upper, help="Show peak errors for one film, e.g. G")
    parser.add_argument(
        "--frame", type=int, help="Show both cars at this native step (requires --case)"
    )
    parser.add_argument("--json", action="store_true", help="Include per-film results as JSON")
    args = parser.parse_args()
    if args.frame is not None and args.case is None:
        parser.error("--frame requires --case")

    groups = [args.group] if args.group else list(catalog)
    if args.case:
        groups = [g for g in groups if args.case in catalog[g]["films"]]
        if len(groups) > 1:
            parser.error(f"Select the evaluation with --group. Options: {groups}")
    results = {}
    try:
        for group in groups:
            methods = catalog[group]["methods"]
            if args.method and args.method not in methods:
                continue
            films = load_group(group, catalog)
            table = {}
            for method in [args.method] if args.method else methods:
                if args.case:
                    table[method] = describe(films[args.case], method, args.policy, args.frame)
                else:
                    table[method] = evaluate(films, method, args.policy)
            results[group] = table
    except (OSError, KeyError, TypeError, ValueError) as error:
        parser.error(str(error))
    if not results:
        parser.error("No data for that combination of group, method and case")
    if args.json:
        print(json.dumps(results, allow_nan=False, indent=2))
    elif args.case:
        print_case(results, args.case, args.policy)
    else:
        print_table(results, args.policy)


if __name__ == "__main__":
    main()
