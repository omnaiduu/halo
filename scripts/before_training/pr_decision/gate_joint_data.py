"""Convert v4 PR evidence into joint questions. No network, model calls or changes to source files."""

import argparse
import hashlib
import json
import random
import re
from collections import Counter
from pathlib import Path

from gate_joint import encode_pr
from tokenizers import Tokenizer


def contexts(root, split):
    if split == "train":
        meta = json.loads((root / "train/train_meta.json").read_text())
        with (root / "train/train_rows.jsonl").open() as f:
            for row, line in zip(meta, f, strict=True):
                if row["task"] == "kimi_behavior":
                    yield row, json.loads(line)["prompt"][0]["content"]
    else:
        for row in json.loads((root / "eval_rows.json").read_text()):
            if row["task"] == "kimi_behavior":
                yield row, row["prompt"]


def questions(label, components, paths, rng):
    output = []
    test = label["split"] == "eval"

    def add(task, source, prompt, choices, answer):
        choices = list(choices)
        rng.shuffle(choices)
        output.append(
            {"task": task, "source": source, "question": prompt, "choices": choices, "answer": choices.index(answer)}
        )

    def binary(task, source, prompt, flag):
        add(task, source, prompt, ["Yes", "No"], "Yes" if flag else "No")

    behavior = {
        "behavior_change": "Runtime behavior changes",
        "refactor_only": "Maintenance with unchanged behavior",
        "docs_or_tests_only": "Only docs or tests change",
    }
    add(
        "behavior",
        "kimi",
        "Which impact category fits this patch?" if test else "How does the modification affect runtime behavior?",
        behavior.values(),
        behavior[label["behavior_change"]],
    )
    add(
        "component",
        "kimi",
        "Choose the subsystem most directly affected."
        if test
        else "What part of the project does this change mainly concern?",
        components.values(),
        components[label["component"]],
    )
    add(
        "effort",
        "kimi",
        "Estimate the depth of review warranted." if test else "How much careful review is needed?",
        ["low", "medium", "high"],
        label["review_effort"],
    )
    binary(
        "caller_impact",
        "kimi",
        "Could existing consumers need edits or see different behavior?"
        if test
        else "Would callers or importers need changes or behave differently?",
        label["public_api_change"] == "yes",
    )

    # Three counterfactual pairs about the same evidence. Do not infer a missing path from a partial list.
    tests = [bool(re.search(r"(^|[./_-])tests?([./_-]|$)", p.lower())) for p, _, _ in paths]
    edits = [removed > 0 for _, _, removed in paths]
    groups = [p.partition("/")[0] if "/" in p else "." for p, _, _ in paths]

    def rule(task, a, b, flag):
        binary(task, "file_list", b if test else a, flag)

    rule(
        "test_any",
        "Flag any path with a test or tests segment.",
        "Does at least one listed path contain the test marker?",
        any(tests),
    )
    rule(
        "test_only",
        "Flag only if every path has a test or tests segment.",
        "Is the entire patch restricted to paths with the test marker?",
        all(tests),
    )
    rule(
        "remove_any",
        "Escalate if a line is removed anywhere.",
        "Should a rule requiring review for any deletion trigger?",
        any(edits),
    )
    rule(
        "remove_all",
        "Escalate only when every changed file loses at least one line.",
        "Do all affected files show deletions?",
        all(edits),
    )
    rule(
        "cross_area",
        "Flag changes spanning two or more top-level areas.",
        "Would a policy allowing only a single top-level area flag this change?",
        len(set(groups)) >= 2,
    )
    rule(
        "many_areas",
        "Flag changes spanning three or more top-level areas.",
        "Would a policy allowing up to two top-level areas flag this change?",
        len(set(groups)) >= 3,
    )
    rng.shuffle(output)
    return output


def build(root, out, tokenizer, limit):
    raw = root / "kimi_labels"
    labels = [json.loads(x) for x in (raw / "labels.jsonl").read_text().splitlines()]
    by_id = {(r["repo"], int(r["number"])): r for r in labels}
    if len(labels) != len(by_id):
        raise ValueError("Duplicate PR labels")
    components = json.loads((raw / "components.json").read_text())
    out.mkdir(parents=True, exist_ok=True)
    seen = set()
    fingerprints = set()
    repos = set()
    for split in ("train", "eval"):
        stats = Counter()
        lengths = []
        records = []
        split_repos = set()
        for row, prompt in contexts(root / "prwork", split):
            key = (row["repo"], int(row["number"]))
            label = by_id[key]
            if key in seen or label["split"] != split or key[0] in repos:
                raise ValueError(f"Duplicate PR or split mismatch: {key}")
            seen.add(key)
            split_repos.add(key[0])
            start = prompt.index("Repository: " + key[0])
            context, sep, _ = prompt[start:].rpartition("\nQuestion: ")
            if not sep:
                raise ValueError("Question boundary missing")
            header, body = context.split("\nDiff (may be cut):\n", 1)
            diff = body.split("\n\nDescription:\n", 1)[0]
            match = re.search(r"Changed files \((\d+) files,", header)
            paths = [(p, int(a), int(d)) for p, a, d in re.findall(r"^  (.+) \(\+(\d+) -(\d+)\)$", header, re.M)]
            if not paths or not match or len(paths) != int(match[1]):
                stats["partial_listing"] += 1
                continue
            if len(diff) >= 12000:
                stats["possibly_truncated"] += 1
                continue
            fingerprint = hashlib.sha256(diff.encode()).hexdigest()
            if fingerprint in fingerprints:
                stats["duplicate_diff"] += 1
                continue
            context = (
                "Test marker: test or tests as a segment separated by / . _ or -, case insensitive. "
                "Areas are top-level folders, with all root files in one area. Use listed deletion counts.\n" + context
            )
            rng = random.Random(f"joint-v1:{key[0]}:{key[1]}")
            qs = questions(label, components[key[0]], paths, rng)
            try:
                packed = encode_pr(tokenizer, context, [(q["question"], q["choices"]) for q in qs], limit)
            except ValueError as exc:
                if "tokens exceed" not in str(exc):
                    raise
                stats["over_limit"] += 1
                continue
            packed.labels([q["answer"] for q in qs])
            fingerprints.add(fingerprint)
            lengths.append(packed.input_ids.shape[1])
            records.append({"repo": key[0], "number": key[1], "context": context, "questions": qs})
        repos.update(split_repos)
        random.Random(13).shuffle(records)
        if not records:
            raise ValueError("No complete PRs")
        if split == "train":
            # Split before training. Never use the seven held-out repositories for tuning.
            n_dev = max(1, len(records) // 20)
            (out / "dev.jsonl").write_text("".join(json.dumps(r) + "\n" for r in records[:n_dev]))
            records = records[n_dev:]
            print("dev", n_dev, "PRs (included in train token count below)")
        dest = out / f"{split}.jsonl"
        dest.write_text("".join(json.dumps(r) + "\n" for r in records))
        print(split, len(records), "PRs", sum(lengths), "tokens", max(lengths), "max", stats, flush=True)
    if seen != set(by_id):
        raise ValueError("Mismatch between PR prompts and labels")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("backup", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("tokenizer", type=Path)
    parser.add_argument("--limit", type=int, default=5120)
    args = parser.parse_args()
    build(args.backup, args.output, Tokenizer.from_file(str(args.tokenizer)), args.limit)
