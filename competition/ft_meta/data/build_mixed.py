"""Writes the RL test's task set: the training rows whose four graded pre-test tries got different grades.
usage: build_mixed.py <scored.jsonl> <train.jsonl> <out.jsonl>"""

import collections
import json
import sys
from pathlib import Path

scored, train, out = map(Path, sys.argv[1:4])
grades = collections.defaultdict(list)
for row in map(json.loads, scored.read_text().splitlines()):
    if row["grade"] is not None:
        grades[row["id"]].append(row["grade"])
mixed = {task for task, g in grades.items() if len(g) == 4 and len(set(g)) > 1}
rows = [row for row in map(json.loads, train.read_text().splitlines()) if row["id"] in mixed]
assert all(row["split"] == "train" for row in rows)
with out.open("w") as fh:
    for row in rows:
        fh.write(json.dumps(row, ensure_ascii=False) + "\n")
print(f"{len(rows)} mixed tasks of {len(grades)} graded;", dict(collections.Counter(r["kind"] for r in rows)))
