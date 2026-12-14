"""Held-out evaluation for PR One. Paired seeds vary question order and answer positions."""

import argparse
import json
import random
import statistics
import time
from pathlib import Path

import torch
from gate_joint import decide
from gate_joint_eval import evaluate
from huggingface_hub import snapshot_download
from peft import PeftModel
from tokenizers import Tokenizer
from transformers import AutoModelForCausalLM, set_seed

BASE = "unsloth/gpt-oss-20b-BF16"
REV = "5a6fe4c0c1a86147cb9dc1bb99486e61d12a3c9e"
ADAPTER = "omnaidu23/halo-pr-one"
DATA = "omnaidu23/halo-pr-one-data"


def permute(lines, seed):
    for line in lines:
        row = json.loads(line)
        rng = random.Random(f"{seed}/{row['repo']}/{row['number']}")
        rng.shuffle(row["questions"])
        for q in row["questions"]:
            answer = q["choices"][q["answer"]]
            rng.shuffle(q["choices"])
            q["answer"] = q["choices"].index(answer)
        yield json.dumps(row)


def speed(model, tok, lines):
    """Same adapter and question scoring. Includes tokenization and synchronization."""
    out = []
    for i, line in enumerate(lines[:18]):
        row = json.loads(line)
        qs = row["questions"]
        for mode in ["joint", "serial"] if i % 2 else ["serial", "joint"]:
            groups = [qs] if mode == "joint" else [[q] for q in qs]
            torch.cuda.synchronize()
            start = time.perf_counter()
            pred = [p for group in groups for p in decide(model, tok, row["context"], group)]
            torch.cuda.synchronize()
            seconds = time.perf_counter() - start
            if i >= 2:
                hits = sum(a["index"] == b["answer"] for a, b in zip(pred, qs, strict=True))
                out.append({"mode": mode, "row": i, "seconds": seconds, "hits": hits})
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--side", choices=["base", "adapter", "both"], default="both")
    parser.add_argument("--data", type=Path)
    parser.add_argument("--adapter", type=Path)
    parser.add_argument("--base", type=Path)
    parser.add_argument("--output", type=Path, default=Path("/tmp/pr-one-results"))
    parser.add_argument("--seed", type=int, nargs="+", default=[42, 43, 44])
    args = parser.parse_args()
    start = time.perf_counter()
    data = args.data or Path(snapshot_download(DATA, repo_type="dataset", allow_patterns=["*.jsonl"]))
    base = args.base or Path(snapshot_download(BASE, revision=REV))
    tok = Tokenizer.from_file(str(base / "tokenizer.json"))
    args.output.mkdir(exist_ok=True, parents=True)
    model = AutoModelForCausalLM.from_pretrained(base, dtype="auto", device_map="auto", local_files_only=True)
    summary = {}
    for side in ["base", "adapter"] if args.side == "both" else [args.side]:
        if side == "adapter":
            model = PeftModel.from_pretrained(model, str(args.adapter or ADAPTER))
        for split in ["eval", "novel"]:
            lines = (data / f"{split}.jsonl").read_text().splitlines()
            if len(lines) != 216:
                raise ValueError("Expected all 216 evaluation PRs")
            reports = []
            for seed in args.seed:
                set_seed(seed)
                report = evaluate(model, tok, permute(lines, seed))
                reports.append({"seed": seed, **report})
                print(side, split, seed, report["per_source"], flush=True)
            (args.output / f"{side}-{split}.json").write_text(json.dumps(reports, allow_nan=False))
            summary[f"{side}-{split}"] = {
                k: statistics.mean(x["per_source"][k]["accuracy"] for x in reports) for k in reports[0]["per_source"]
            }
        if side == "adapter":
            times = speed(model, tok, (data / "dev.jsonl").read_text().splitlines())
            (args.output / "timings.json").write_text(json.dumps(times))
    summary["seconds"] = time.perf_counter() - start
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
