"""Join the eval questions into one file the scorer reads, plus 300 MMLU-Pro questions to watch general skill.

Usage: python3 gate_eval_set.py <risk+area rows.json> <typed_rows.json> <heldout_rows.json> <out eval_rows.json>
Keeps every risk, risk level, change type and held-out row, and a seeded sample of 150 area and 100 team rows.
"""

import json
import random
import string
import sys
from collections import Counter
from pathlib import Path

from datasets import load_dataset

SEED = 3
SAMPLED = {"area": 150, "team": 100}
MMLU_ROWS = 300


def mmlu_rows(rng: random.Random) -> list[dict]:
    test = load_dataset("TIGER-Lab/MMLU-Pro", split="test")
    rows = []
    for i in rng.sample(range(len(test)), MMLU_ROWS):
        q = test[i]
        letters = list(string.ascii_uppercase[: len(q["options"])])
        options = "\n".join(f"{k}) {o}" for k, o in zip(letters, q["options"], strict=True))
        rows.append(
            {
                "type": "choice",
                "task": "mmlu_pro",
                "letters": letters,
                "number": str(q["question_id"]),
                "truth": q["answer"],
                "prompt": f"{q['question']}\n\n{options}\nGive only the letter of your answer.",
            }
        )
    return rows


def main() -> None:
    risk_area, typed, heldout, out = sys.argv[1:5]
    rng = random.Random(SEED)
    rows = json.loads(Path(heldout).read_text())
    for r in json.loads(Path(risk_area).read_text()) + json.loads(Path(typed).read_text()):
        rows.append(r)
    for task, n in SAMPLED.items():
        pool = [r for r in rows if r["task"] == task]
        keep = {id(r) for r in rng.sample(pool, min(n, len(pool)))}
        rows = [r for r in rows if r["task"] != task or id(r) in keep]
    rows += mmlu_rows(rng)
    Path(out).write_text(json.dumps(rows))
    print(len(rows), dict(Counter(r["task"] for r in rows)))


if __name__ == "__main__":
    main()
