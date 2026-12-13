"""Score motion supplements on the same boxes as the recorded decisions."""

import json
from pathlib import Path

from estimate_geometry.from_video.benchmark.metrics import aggregate, score_film
from estimate_geometry.from_video.benchmark.score import DATA, load_group
from estimate_geometry.from_video.contact.motion import decide

HERE = Path(__file__).resolve().parent
METHOD = "repeated"


def has_support(steps, launch, late_steps):
    """Check real samples on the chord and at every later measurement."""
    if type(launch) is not int or steps != sorted(set(steps)):
        return False
    required = {launch + t for t in (*range(-1, 7), *late_steps)}
    return required.issubset(steps)


def supplement(answers, steps, packet, observations):
    """Keep a prior decision intact. No reference box or event label enters this step."""
    original = answers["conditional"]
    if any(answers[stage] != "unknown" for stage in ("initial", "ground", "conditional")):
        return original
    if packet is None:
        return original
    sample = observations[packet["sample"]]
    launch = packet["launch"]
    if not has_support(steps, launch, sample["late_steps"]):
        return original
    answer = decide(sample, original, packet["motion_status"])
    return launch + int(answer) if answer in ("+2", "+3") else answer


def compare(films, packets, observations):
    if not packets.keys() <= films.keys():
        raise ValueError("Motion sample does not match a recording")
    before, after, conservative = {}, {}, {}
    for key, film in films.items():
        run = film["runs"][METHOD]
        updated = run
        if "failure" not in run:
            steps = [frame["step"] for frame in run["frames"]]
            result = supplement(run["decisions"], steps, packets.get(key), observations)
            updated = dict(run, decisions=dict(run["decisions"], conditional=result))
        revised = dict(film, runs={METHOD: updated})
        before[key] = score_film(film, METHOD)
        after[key] = score_film(revised, METHOD)
        conservative[key] = score_film(revised, METHOD, "conservative")
    return {"before": before, "after": after, "conservative": conservative}


def main():
    catalog = json.loads((DATA / "catalog.json").read_bytes())
    observations = json.loads((HERE / "observations.json").read_bytes())
    inputs = json.loads((HERE / "review_inputs.json").read_bytes())
    print("Repeated height | native steps at 20 Hz | joint geometry and first event")
    for name, packets in inputs.items():
        films = load_group(name, catalog)
        results = compare(films, packets, observations)
        print(name)
        for k in films:
            old = results["before"][k]["decision"]
            new = results["after"][k]["decision"]
            print(f"  {k}: {old} -> {new}")
        for arm, rows in results.items():
            numbers = aggregate(rows)
            print(f"  {arm}: {numbers['joint']}/{numbers['films']}")


if __name__ == "__main__":
    main()
