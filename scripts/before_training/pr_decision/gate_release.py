"""Project a joint PR record onto a metadata-only input for the public model."""

import argparse
import json
import re
from pathlib import Path

from gate_novel import build_row


def project(row):
    context = row["context"].split("\nDiff (may be cut):\n", 1)[0]
    title, sep, listing = context.partition("\nChanged files (")
    if not sep:
        raise ValueError("Missing file list")
    title = re.sub(r"https?://\S+|[\w.+-]*@[\w.-]+", "[redacted]", title)
    clean = {**row, "context": title + sep + listing}
    build_row(clean)
    return clean


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    for split in ("train", "dev", "eval"):
        with (args.output / f"{split}.jsonl").open("x") as out:
            for line in (args.source / f"{split}.jsonl").read_text().splitlines():
                print(json.dumps(project(json.loads(line))), file=out)
    with (args.output / "novel.jsonl").open("x") as out:
        for line in (args.output / "eval.jsonl").read_text().splitlines():
            print(json.dumps(build_row(json.loads(line))), file=out)
