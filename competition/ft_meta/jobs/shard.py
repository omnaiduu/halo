"""Splits a task file into shards of a shuffled order (fixed seed), so any set of finished shards is a random sample."""

import json
import random
import sys
from pathlib import Path

source, out_dir, size = Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3])
rows = [line for line in source.read_text().splitlines() if line.strip()]
random.Random(0).shuffle(rows)
out_dir.mkdir(parents=True, exist_ok=True)
for start in range(0, len(rows), size):
    (out_dir / f"{source.stem}-{start // size:02d}.jsonl").write_text("\n".join(rows[start : start + size]) + "\n")
print(f"{len(rows)} rows of {json.loads(rows[0]).keys()} in {-(-len(rows) // size)} shards")
