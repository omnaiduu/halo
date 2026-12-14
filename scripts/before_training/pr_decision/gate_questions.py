"""Build the no-thinking test: real PRs, two question kinds, answers from history and from changed paths.

risk:  "Will this PR need a revert or a follow-up fix?" truth = what happened later in git (gate_labels.py), on every
       risky PR of every held-out repo, each with two safe PRs of the same repo and fortnight.
area:  "Does this PR touch <a system described in words>?" truth = changed paths (vllm and transformers only).

Usage: python3 gate_questions.py <work_dir>   (reads gate_outcomes.py output there, writes rows.json)
"""

import concurrent.futures as cf
import json
import random
import re
import sys
from pathlib import Path

from gate_labels import HELD_OUT_REPOS, SAFE_PER_RISKY, pair_safe, risk_title
from gate_typed_questions import changed, pr_diff, pr_view

AREAS = {
    "huggingface/transformers": {
        "the code that loads and saves model weights": r"^src/transformers/(modeling_utils\.py|core_model_loading\.py|utils/hub\.py)",
        "text generation and decoding": r"^src/transformers/generation/",
        "the Trainer training loop and its arguments": r"^src/transformers/(trainer[^/]*\.py|training_args\.py)",
        "the shared tokenizer machinery (not one model's tokenizer)": r"^src/transformers/tokenization_utils",
        "quantization support": r"^src/transformers/quantizers/",
        "the attention implementations and masks shared by all models": r"^src/transformers/(masking_utils\.py|modeling_flash_attention_utils\.py|integrations/(sdpa|flash|flex)_)",
        "CI and release automation": r"^(\.github/|\.circleci/)",
    },
    "vllm-project/vllm": {
        "the request scheduler": r"^vllm/v1/core/sched/",
        "the KV cache memory manager": r"^vllm/v1/core/(kv_cache|block_pool)",
        "attention backends and kernels": r"^(vllm/v1/attention/|vllm/attention/|csrc/attention/)",
        "multi-GPU and multi-node communication": r"^vllm/distributed/",
        "the OpenAI-compatible HTTP API server": r"^vllm/entrypoints/openai/",
        "Mixture-of-Experts layers and kernels": r"^(vllm/model_executor/layers/fused_moe/|csrc/moe/)",
        "quantization methods and kernels": r"^(vllm/model_executor/layers/quantization/|csrc/quantization/)",
        "CI and build configuration": r"^(\.buildkite/|\.github/|setup\.py|CMakeLists\.txt|docker/)",
    },
}


def risk_prompt(repo: str, pr: str) -> str:
    return (
        f"You gate pull requests for {repo} before merge. Policy: a pull request needs a human reviewer "
        "if it is likely to break something, so that it later gets reverted or needs a follow-up fix.\n\n"
        f"{pr}Question: Is this pull request safe to merge without a human reviewer?\n"
        "A) Safe: it will not need a revert or a follow-up fix\n"
        "B) Risky: it is likely to be reverted or need a follow-up fix\n"
        "Answer with one letter."
    )


def area_prompt(repo: str, pr: str, area: str) -> str:
    return (
        f"You gate pull requests for {repo} before merge. Policy: any pull request that changes {area} "
        "must be reviewed by that system's owners.\n\n"
        f"{pr}Question: Does this pull request change {area}?\n"
        "A) No, it does not change it\nB) Yes, it changes it\nAnswer with one letter."
    )


def main() -> None:
    work = sys.argv[1]
    rng = random.Random(0)
    jobs = []
    for repo in HELD_OUT_REPOS:
        data = json.loads(Path(f"{work}/{repo.replace('/', '__')}.json").read_text())
        for bad, goods in pair_safe(data, sorted(data["bad"], key=int), rng).items():
            jobs.append((repo, bad, True, data["meta"][bad]["subject"], data["meta"][bad]["date"], bad))
            jobs += [(repo, g, False, data["meta"][g]["subject"], data["meta"][g]["date"], bad) for g in goods]

    def get(job):
        repo, n = job[0], job[1]
        return job, pr_diff(repo, n)

    with cf.ThreadPoolExecutor(16) as pool:
        fetched = list(pool.map(get, jobs))
    diffs = {(j[0], j[1]): d for j, d in fetched if d}
    print(f"diffs fetched {len(diffs)}/{len(jobs)}")

    rows, kept_goods = [], {}
    for repo, n, bad, subject, date, of in jobs:
        diff = diffs.get((repo, n))
        if not diff:
            continue
        if not bad:
            if kept_goods.get((repo, of), 0) >= SAFE_PER_RISKY:
                continue
            kept_goods[(repo, of)] = kept_goods.get((repo, of), 0) + 1
        files = changed(diff)
        title = risk_title(subject)
        pr = pr_view(repo, files, diff, title)
        rows.append(
            {
                "type": "noul",
                "task": "risk",
                "letters": ["A", "B"],
                "repo": repo,
                "number": n,
                "date": date,
                "title": title,
                "truth": "B" if bad else "A",
                "files": len(files),
                "lines": sum(f["add"] + f["del"] for f in files),
                "prompt": risk_prompt(repo, pr),
            }
        )
        if repo not in AREAS:
            continue
        paths = [f["path"] for f in files]
        hits = [a for a, rx in AREAS[repo].items() if any(re.search(rx, p) for p in paths)]
        misses = [a for a in AREAS[repo] if a not in hits]
        for area, truth in ([(rng.choice(hits), "B")] if hits else []) + (
            [(rng.choice(misses), "A")] if misses else []
        ):
            rows.append(
                {
                    "type": "noul",
                    "task": "area",
                    "letters": ["A", "B"],
                    "repo": repo,
                    "number": n,
                    "date": date,
                    "title": title,
                    "area": area,
                    "truth": truth,
                    "prompt": area_prompt(repo, pr, area),
                }
            )
    Path(f"{work}/rows.json").write_text(json.dumps(rows))
    for task in ("risk", "area"):
        sub = [r for r in rows if r["task"] == task]
        print(task, len(sub), "truth B:", sum(r["truth"] == "B" for r in sub))


if __name__ == "__main__":
    main()
