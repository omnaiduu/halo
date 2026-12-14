"""Generate a separate compositional policy diagnostic from complete joint PR file lists.

The generator never reads the original questions or labels. Each label is a
deterministic function of paths and per-file edit counts, independent of the diff.
"""

import argparse
import json
import random
import re
from pathlib import Path


def build_row(row):
    repo, number, context = row["repo"], row["number"], row["context"]
    header, sep, _ = context.partition("\nDiff (may be cut):\n")
    match = re.search(r"^Changed files \((\d+) files, \+(\d+) -(\d+) in total\):$", header, re.M)
    if not match:
        raise ValueError(f"Missing file list for {repo}#{number}")
    files = []
    for line in header[match.end() :].strip("\n").splitlines():
        entry = re.fullmatch(r"  (.+) \(\+(\d+) -(\d+)\)", line)
        if not entry:
            raise ValueError(f"Malformed file entry for {repo}#{number}")
        path, added, removed = entry.groups()
        files.append((path, int(added), int(removed)))
    plus = sum(a for _, a, _ in files)
    minus = sum(d for _, _, d in files)
    if not files or (len(files), plus, minus) != tuple(map(int, match.groups())):
        raise ValueError(f"Inconsistent file list for {repo}#{number}")
    areas = {p.split("/")[0] if "/" in p else None for p, _, _ in files}
    marker = re.compile(r"(^|[./_-])tests?([./_-]|$)", re.I)
    tests = [bool(marker.search(p)) for p, _, _ in files]
    rng = random.Random(f"novel-v1:{repo}:{number}")
    questions = []

    def add(task, prompt, answer, options=("Yes", "No")):
        choices = list(options)
        rng.shuffle(choices)
        questions.append(
            {"task": task, "question": prompt, "choices": choices, "answer": choices.index(answer), "source": "novel"}
        )

    add(
        "mixed_paths",
        "Are there both paths with the test marker and paths without it?",
        "Yes" if any(tests) and not all(tests) else "No",
    )
    add(
        "outside_deletion",
        "Does at least one path without a test marker have a nonzero deletion count?",
        "Yes" if any(d > 0 and not marker.search(p) for p, _, d in files) else "No",
    )
    add(
        "single_area_edit",
        "Does the patch stay in one top-level area AND include at least one deletion?",
        "Yes" if len(areas) == 1 and minus > 0 else "No",
    )
    add(
        "review_union",
        "Flag a PR if it touches multiple top-level areas OR has a path with the test marker. Flag this PR?",
        "Yes" if len(areas) > 1 or any(tests) else "No",
    )
    add(
        "net_lines",
        "How does the total number of added lines compare with deleted lines?",
        "More" if plus > minus else "Fewer" if plus < minus else "Equal",
        ("More", "Fewer", "Equal"),
    )
    rng.shuffle(questions)
    return {"repo": repo, "number": number, "context": context, "questions": questions}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    rows = [build_row(json.loads(line)) for line in args.input.read_text().splitlines()]
    if not rows or len({(r["repo"], r["number"]) for r in rows}) != len(rows):
        parser.error("Input must contain distinct PRs and at least one row")
    with args.output.open("x") as stream:
        for row in rows:
            print(json.dumps(row), file=stream)
