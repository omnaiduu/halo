"""Score one sequence per PR with a local Hugging Face checkpoint and an optional local adapter.

python gate_joint_eval.py --data heldout.jsonl --model ./base --adapter ./adapter --tokenizer tokenizer.json
--check-order adds a separate reversed-question pass. It never changes the primary scores.
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import torch
from gate_joint import decide
from peft import PeftModel
from tokenizers import Tokenizer
from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed


def validate_row(row):
    """Validate a labelled PR before inference. Reject invalid rows instead of reducing the denominator."""
    for key in ("repo", "context"):
        if not isinstance(row[key], str) or not row[key].strip():
            raise ValueError(f"Expected nonempty {key}")
    if type(row["number"]) is not int or row["number"] <= 0:
        raise ValueError("Expected positive PR number")
    if not isinstance(row["questions"], list) or not row["questions"]:
        raise ValueError("Expected a nonempty list of questions")
    for q in row["questions"]:
        for key in ("question", "source", "task"):
            if not isinstance(q[key], str) or not q[key].strip():
                raise ValueError(f"Expected nonempty {key}")
        if not isinstance(q["choices"], list) or not all(isinstance(x, str) for x in q["choices"]):
            raise ValueError("Expected choices as a list of strings")
        if type(q["answer"]) is not int or not 0 <= q["answer"] < len(q["choices"]):
            raise ValueError("Answer outside choices")


def metrics(rows):
    """Top-choice accuracy and expected calibration error over ten equal-width confidence bins."""
    gaps = [0.0] * 10
    correct = 0
    for hit, confidence in rows:
        gaps[min(int(confidence * 10), 9)] += confidence - hit
        correct += hit
    return {"n": len(rows), "accuracy": correct / len(rows), "ece": sum(map(abs, gaps)) / len(rows)}


@torch.inference_mode()
def evaluate(model, tokenizer, lines, *, limit=5120, check_order=False):
    seen = set()
    all_scores = []
    by_task = defaultdict(list)
    by_source = defaultdict(list)
    recall = defaultdict(lambda: defaultdict(list))
    flips = 0
    contrasts = defaultdict(list)
    model.eval()
    for line_no, line in enumerate(lines, 1):
        try:
            row = json.loads(line)
            validate_row(row)
            key = (row["repo"], row["number"])
            if key in seen:
                raise ValueError(f"Duplicate PR {key}")
            seen.add(key)
            questions = row["questions"]
            primary = decide(model, tokenizer, row["context"], questions, limit)
            if check_order:
                secondary = decide(model, tokenizer, row["context"], questions[::-1], limit)
                flips += sum(a["index"] != b["index"] for a, b in zip(primary, reversed(secondary), strict=True))
            answers = {}
            for q, result in zip(questions, primary, strict=True):
                score = (result["index"] == q["answer"], result["confidence"])
                answers[q["task"]] = (q["choices"][q["answer"]], score[0])
                recall[q["task"]][answers[q["task"]][0]].append(score[0])
                all_scores.append(score)
                by_task[q["task"]].append(score)
                by_source[q["source"]].append(score)
            for a, b in (("test_any", "test_only"), ("remove_any", "remove_all"), ("cross_area", "many_areas")):
                if a in answers and b in answers and answers[a][0] != answers[b][0]:
                    contrasts[f"{a}/{b}"].append(answers[a][1] and answers[b][1])
        except (KeyError, ValueError, TypeError) as exc:
            raise ValueError(f"Invalid evaluation at line {line_no}: {exc}") from exc
    if not all_scores:
        raise ValueError("Empty evaluation set")
    report = {
        "prs": len(seen),
        "contrasts": {k: {"n": len(v), "both_correct": sum(v) / len(v)} for k, v in contrasts.items()},
        "overall": metrics(all_scores),
        "recall": {
            task: {name: {"n": len(hits), "recall": sum(hits) / len(hits)} for name, hits in groups.items()}
            for task, groups in recall.items()
        },
        "per_task": {key: metrics(rows) for key, rows in by_task.items()},
        "per_source": {key: metrics(rows) for key, rows in by_source.items()},
    }
    if check_order:
        report["reversed_question_flip_rate"] = flips / len(all_scores)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--adapter", type=Path)
    parser.add_argument("--tokenizer", type=Path, help="Local tokenizer.json or directory, defaults to --model")
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--limit", type=int, default=5120)
    parser.add_argument("--check-order", action="store_true")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    set_seed(args.seed)
    path = args.tokenizer or args.model
    tokenizer = (
        Tokenizer.from_file(str(path))
        if path.is_file()
        else AutoTokenizer.from_pretrained(path, local_files_only=True)
    )
    model = AutoModelForCausalLM.from_pretrained(args.model, local_files_only=True, dtype="auto", device_map="auto")
    if args.adapter:
        model = PeftModel.from_pretrained(model, str(args.adapter), local_files_only=True)
    with args.data.open(encoding="utf-8") as lines:
        report = evaluate(model, tokenizer, lines, limit=args.limit, check_order=args.check_order)
    print(json.dumps({"seed": args.seed, **report}, allow_nan=False, sort_keys=True))


if __name__ == "__main__":
    main()
