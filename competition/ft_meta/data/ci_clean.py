"""Applies the hard-spec cleaning to specs written before it existed: drops weak keywords (everyday words, names, days,
dates, times) and the anchors the verifier's careful reply left out. A spec that no longer passes is marked, not kept.
usage: ci_clean.py <in.jsonl> <out.jsonl>"""

import json
import sys
from pathlib import Path

from ci_write import drop_unasked_anchors, spec_problems


def main() -> None:
    rows = [json.loads(line) for line in Path(sys.argv[1]).read_text(encoding="utf-8").splitlines()]
    kept = 0
    for row in rows:
        if row["status"] != "ok" or not row["seed"].get("hard"):
            continue
        problems = spec_problems(row["spec"], hard=True)
        drop_unasked_anchors(row["spec"], row["verify"]["reply"])
        if problems:
            row["status"] = "clean: " + "; ".join(problems)
        else:
            kept += 1
    Path(sys.argv[2]).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    print(f"{kept} specs pass after cleaning")


if __name__ == "__main__":
    sys.exit(main())
