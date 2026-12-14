"""Frequency baseline. Fit answer text on the supplied training rows and evaluate a separate split."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path


def group(row, q):
    return q["task"], row["repo"] if q["task"] == "component" else None


def frequency(train, dev):
    counts = defaultdict(Counter)
    seen = set()
    for row in train:
        seen.add((row["repo"], row["number"]))
        for q in row["questions"]:
            counts[group(row, q)][q["choices"][q["answer"]]] += 1
    results = defaultdict(Counter)
    for row in dev:
        if (row["repo"], row["number"]) in seen:
            raise ValueError("Overlapping PRs")
        for q in row["questions"]:
            task = q["task"]
            ranking = counts[group(row, q)].most_common()
            prediction = next((c for c, _ in ranking if c in q["choices"]), None)
            for label in (task, q["source"], "overall"):
                results[label]["n"] += 1
                results[label]["unknown"] += int(prediction is None)
                results[label]["hits"] += int(prediction == q["choices"][q["answer"]])
    return dict(results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("train", type=Path)
    parser.add_argument("dev", type=Path)
    args = parser.parse_args()
    print(
        json.dumps(
            frequency(
                map(json.loads, args.train.read_text().splitlines()),
                map(json.loads, args.dev.read_text().splitlines()),
            )
        )
    )
