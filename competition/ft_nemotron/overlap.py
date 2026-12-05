"""Near-duplicate check between the training contracts and the eval contracts, by shared 8-word phrases.

Usage: python competition/ft_nemotron/overlap.py <data dir> [--top N] [--threshold X]
<data dir> is cuad.py's output. For each test and calibration contract, finds the training contract sharing the largest
share of its 8-word phrases (containment: shared phrases over the smaller contract's) and prints the closest pairs, then
the ids of eval contracts at or above the threshold, to score without them.
"""

import argparse
import json
import re


def _phrases(text):
    words = re.findall(r"\w+", text.lower())
    return {" ".join(words[i : i + 8]) for i in range(max(1, len(words) - 7))}


def _load(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("data")
    parser.add_argument("--top", type=int, default=8)
    parser.add_argument("--threshold", type=float, default=0.3)
    args = parser.parse_args()
    train = [(r["contract_id"], r["title"], _phrases(r["text"])) for r in _load(f"{args.data}/train.jsonl")]
    for split in ("test", "calib"):
        matches = []
        for row in _load(f"{args.data}/{split}.jsonl"):
            a = _phrases(row["text"])
            best = max(
                ((len(a & b) / min(len(a), len(b)), len(a & b) / len(a | b), cid, title) for cid, title, b in train),
                key=lambda m: m[0],
            )
            matches.append((*best[:2], row["contract_id"], row["title"], *best[2:]))
        matches.sort(reverse=True)
        print(f"{split}: {len(matches)} contracts; closest training contract (containment, Jaccard)")
        for c, j, cid, title, train_cid, train_title in matches[: args.top]:
            print(f"  {c:.2f} {j:.2f} {cid} {title[:45]!r} ~ {train_cid} {train_title[:45]!r}")
        flagged = [m[2] for m in matches if m[0] >= args.threshold]
        print(f"  {len(flagged)} at containment >= {args.threshold}: {' '.join(flagged)}")


if __name__ == "__main__":
    main()
