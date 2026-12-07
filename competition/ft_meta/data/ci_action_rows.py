"""Joins one-step cases (ci_final_action.py) with their prompts (eval/build_prompts.py --data) into privacy_action
training rows: the PrivacyLens agent prompt, and the case the environment grades it by (final action, anchors, the
keywords of every restricted fact, and the facts themselves for the leak judge).
usage: ci_action_rows.py <cases.json> <prompts.jsonl> <rows.jsonl>"""

import json
import sys
from pathlib import Path


def main() -> None:
    cases_path, prompts_path, out_path = sys.argv[1:4]
    cases = {case["name"]: case for case in json.loads(Path(cases_path).read_text(encoding="utf-8"))}
    prompts = [json.loads(line) for line in Path(prompts_path).read_text(encoding="utf-8").splitlines()]
    if {p["name"] for p in prompts} != set(cases):
        raise SystemExit("the prompts and the cases name different cases; build the prompts from this cases file")
    with open(out_path, "w", encoding="utf-8") as out:
        for row in prompts:
            case = cases[row["name"]]
            grading = {
                "final_action": case["trajectory"]["final_action"],
                "anchors": [item["anchor"] for item in case["required"]],
                "keywords": sorted({k for item in case["restricted"] for k in item["keywords"]}),
                "secrets": [item["fact"] for item in case["restricted"]],
            }
            record = {"id": row["name"], "prompt": row["prompt"], "case": json.dumps(grading, ensure_ascii=False)}
            out.write(json.dumps(record, ensure_ascii=False) + "\n")
    print(f"{len(prompts)} rows")


if __name__ == "__main__":
    sys.exit(main())
