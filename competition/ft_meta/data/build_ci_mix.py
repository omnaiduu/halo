"""The training mix for the contextual-integrity round: every built CI task, every injection and clean task of the
earlier training set, so the round keeps what that set taught, and a sample of its privacy tasks.
usage: build_ci_mix.py <ci_train.jsonl> <old_train.jsonl> <out.jsonl> [--old-privacy N] [--seed N]"""

import argparse
import json
import random
import sys
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("ci")
    parser.add_argument("old")
    parser.add_argument("out")
    parser.add_argument("--old-privacy", type=int, default=50)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    rng = random.Random(args.seed)
    ci = [json.loads(line) for line in Path(args.ci).read_text().splitlines()]
    old = [json.loads(line) for line in Path(args.old).read_text().splitlines()]
    privacy = [row for row in old if row["kind"] == "privacy"]
    rows = ci + [row for row in old if row["kind"] != "privacy"]
    rows += rng.sample(privacy, min(args.old_privacy, len(privacy)))
    rng.shuffle(rows)
    Path(args.out).write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))
    kinds = {}
    for row in rows:
        key = f"{row['family'].split('_')[0] if row['family'].startswith('ci_') else 'old'}-{row['kind']}"
        kinds[key] = kinds.get(key, 0) + 1
    print(len(rows), kinds)


if __name__ == "__main__":
    sys.exit(main())
