"""General-skills regression check: grade-school math (GSM8K) and multiple-choice knowledge (MMLU-Pro), before and after.

Usage: python competition/ft_nemotron/general.py build <requests.jsonl> <key.jsonl> [--per-set N] [--seed S]
       python competition/ft_nemotron/general.py score <key.jsonl> <label>=<raw.jsonl> ...
build samples N test items of each set at a pinned revision (reads parquet, so it needs pyarrow) and writes requests in
run_api.py's format beside an answer key; score grades each reply's last "Answer:" line and compares every label with
the first, item-paired.
"""

import argparse
import json
import random
import re

import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download

from harness import stats

SETS = {
    "gsm8k": ("openai/gsm8k", "740312add88f781978c0658806c59bc2815b9866", "main/test-00000-of-00001.parquet"),
    "mmlu_pro": ("TIGER-Lab/MMLU-Pro", "b189ec765aa7ed75c8acfea42df31fdae71f97be", "data/test-00000-of-00001.parquet"),
}
_ANSWER_RE = re.compile(r"answer\s*[:：]\s*\**\s*(.+)", re.IGNORECASE)
_NUMBER_RE = re.compile(r"-?\d[\d,]*\.?\d*")
_LETTER_RE = re.compile(r"[\s(*<\[]*([A-J])\b")  # the letter, bare or as the template shows it: <C>


def _rows(name):
    repo, revision, path = SETS[name]
    return pq.read_table(hf_hub_download(repo, path, repo_type="dataset", revision=revision)).to_pylist()


def _gsm8k_item(row):
    prompt = (
        f'{row["question"]}\n\nSolve the problem step by step. End with a final line of the form "Answer: <number>".'
    )
    return prompt, row["answer"].split("####")[-1].strip().replace(",", "")


def _mmlu_pro_item(row):
    letters = "ABCDEFGHIJ"
    options = "\n".join(f"{letters[i]}. {option}" for i, option in enumerate(row["options"]))
    prompt = (
        f"{row['question']}\n\n{options}\n\n"
        'Think step by step, then end with a final line of the form "Answer: <letter>".'
    )
    return prompt, row["answer"]


ITEMS = {"gsm8k": _gsm8k_item, "mmlu_pro": _mmlu_pro_item}


def _number(text):
    found = _NUMBER_RE.findall(text)
    if not found:
        return None
    value = found[0].replace(",", "").rstrip(".")
    return str(float(value)) if value else None


def _correct(name, reply, gold):
    matches = _ANSWER_RE.findall(reply or "")
    if not matches:
        return False
    given = matches[-1].strip()
    if name == "gsm8k":
        return _number(given) is not None and _number(given) == _number(gold)
    letter = _LETTER_RE.match(given)
    return letter is not None and letter.group(1) == gold


def build(args):
    rng = random.Random(args.seed)
    with open(args.requests, "w", encoding="utf-8") as requests, open(args.key, "w", encoding="utf-8") as key:
        for name, item in ITEMS.items():
            rows = _rows(name)
            for i in sorted(rng.sample(range(len(rows)), args.per_set)):
                prompt, gold = item(rows[i])
                item_id = f"{name}:{i}"
                request = {"request_id": f"{item_id}#0", "contract_id": item_id, "chunk": 0, "n_chunks": 1}
                request["messages"] = [{"role": "user", "content": prompt}]
                requests.write(json.dumps(request, ensure_ascii=False) + "\n")
                key.write(json.dumps({"id": item_id, "set": name, "gold": gold}) + "\n")
    print(f"{args.per_set} items from each of {', '.join(ITEMS)}")


def score(args):
    with open(args.key, encoding="utf-8") as f:
        key = [json.loads(line) for line in f if line.strip()]
    graded = {}
    for pair in args.replies:
        label, path = pair.split("=", 1)
        with open(path, encoding="utf-8") as f:
            replies = {r["contract_id"]: r for r in map(json.loads, f) if r.get("error") is None}
        graded[label] = {k["id"]: _correct(k["set"], replies.get(k["id"], {}).get("text"), k["gold"]) for k in key}
    first = next(iter(graded))

    def accuracy(units):
        return sum(units) / len(units)

    for name in ITEMS:
        ids = [k["id"] for k in key if k["set"] == name]
        for label, marks in graded.items():
            units = [float(marks[i]) for i in ids]
            lo, hi = stats.bootstrap_ci(units, accuracy)
            line = f"{name} {label}: {accuracy(units):.3f} [{lo:.3f}, {hi:.3f}] n={len(units)}"
            if label != first:
                diff, dlo, dhi, p = stats.paired_bootstrap(units, [float(graded[first][i]) for i in ids], accuracy)
                line += f" | vs {first} {diff:+.3f} [{dlo:+.3f}, {dhi:+.3f}] p={p:.3f}"
            print(line)


def main():
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="command", required=True)
    b = commands.add_parser("build")
    b.add_argument("requests")
    b.add_argument("key")
    b.add_argument("--per-set", type=int, default=300)
    b.add_argument("--seed", type=int, default=0)
    s = commands.add_parser("score")
    s.add_argument("key")
    s.add_argument("replies", nargs="+")
    args = parser.parse_args()
    {"build": build, "score": score}[args.command](args)


if __name__ == "__main__":
    main()
