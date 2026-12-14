"""Build the second pilot from joint training rows only, without duplicating PRs."""

import argparse
import json
import random
from collections import Counter
from pathlib import Path

PAIRS = (("test_any", "test_only"), ("remove_any", "remove_all"), ("cross_area", "many_areas"))
INVERSE = {
    "test_any": "Is the test marker absent from every path?",
    "test_only": "Does at least one path lack the test marker?",
    "remove_any": "Are all listed deletion counts zero?",
    "remove_all": "Is at least one listed file free of deletions?",
    "cross_area": "Is the change confined to a single top-level area?",
    "many_areas": "Does the patch touch at most two top-level areas?",
}


def features(row):
    answers = {q["task"]: q["choices"][q["answer"]] for q in row["questions"]}
    return (
        answers["behavior"],
        answers["effort"],
        answers["caller_impact"],
        *(left for left, right in PAIRS if answers[left] != answers[right]),
    )


def vary(row, rng):
    # Reverse both predicates in a pair together, preserving the discordant subset.
    flip = {task for pair in PAIRS if rng.randrange(2) for task in pair}
    for q in row["questions"]:
        if q["task"] in flip:
            if sorted(q["choices"]) != ["No", "Yes"]:
                raise ValueError("Expected binary policy question")
            q["question"] = INVERSE[q["task"]]
            q["answer"] = 1 - q["answer"]


def build(rows):
    keys = {(r["repo"], r["number"]) for r in rows}
    if len(keys) != len(rows) or len(rows) < 400:
        raise ValueError("Need at least 400 unique training PRs")
    rng = random.Random(20261214)
    rng.shuffle(rows)
    # Aim for broader coverage, retaining common cases. Overlapping targets need not all be met.
    targets = {
        "high": 5,
        "medium": 135,
        "Yes": 110,
        "Runtime behavior changes": 180,
        "Only docs or tests change": 110,
        "Maintenance with unchanged behavior": 110,
        "test_any": 140,
        "remove_any": 140,
        "cross_area": 140,
    }
    pool = [(row, features(row)) for row in rows]
    counts = Counter()
    selected = []
    while len(selected) < 400:

        def score(i):
            tags = pool[i][1]
            return ("high" in tags, sum(max(0, 1 - counts[k] / targets[k]) for k in tags if k in targets))

        row, tags = pool.pop(max(range(len(pool)), key=score))
        counts.update(tags)
        vary(row, rng)
        selected.append(row)
    rng.shuffle(selected)
    print(dict(counts))
    return selected


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("train", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    selected = build([json.loads(line) for line in args.train.read_text().splitlines()])
    with args.output.open("x") as out:
        for row in selected:
            print(json.dumps(row), file=out)
