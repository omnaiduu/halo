"""Build held-out PR question kinds whose answers come from git, to test the base model before any training.

Kinds: change_type in other repos (the author's title prefix), ray_component (ray's title tag), title_match with
5 and 10 options, title_describes (yes/no), size_level (score), most_changed_file, and risk at two diff lengths.

Usage: python3 gate_heldout_questions.py <outcomes_dir> <risk_rows.json> <out_dir>
"""

import concurrent.futures as cf
import datetime as dt
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path

from gate_questions import risk_prompt
from gate_typed_questions import DIFF_CHARS, changed, lettered, pr_diff, pr_view

LONG_DIFF_CHARS = 40000
PER_KIND = 80
KIND_REPOS = ("denoland/deno", "vitejs/vite", "vercel/next.js", "sgl-project/sglang")
KINDS = {
    "a bug fix": {"fix", "bug", "bugfix", "hotfix"},
    "a new feature": {"feat", "feature"},
    "documentation": {"docs", "doc"},
    "a refactor with no behavior change": {"refactor"},
    "a performance improvement": {"perf"},
    "tests": {"test", "tests"},
    "CI or build": {"ci", "build"},
    "maintenance such as dependency bumps or cleanup": {"chore"},
}
PREFIX_TO_KIND = {p: k for k, ps in KINDS.items() for p in ps}
RAY_PARTS = {
    "core": "Ray Core: tasks, actors, scheduling and the object store",
    "data": "Ray Data: distributed datasets and data loading",
    "rllib": "RLlib: reinforcement learning",
    "serve": "Ray Serve: serving models behind an HTTP endpoint",
    "train": "Ray Train: distributed training",
    "tune": "Ray Tune: hyperparameter search",
    "dashboard": "the Ray dashboard and its web UI",
    "ci": "CI and build scripts",
}
SIZES = [
    ("tiny: under 10 changed lines", 10),
    ("small: 10 to 49 changed lines", 50),
    ("medium: 50 to 299 changed lines", 300),
    ("large: 300 or more changed lines", 10**9),
]


def split_prefix(subject: str) -> tuple[str | None, str]:
    """The author's kind or area prefix ("fix(x):", "[Core]") and the title without it and without "(#N)"."""
    subject = re.sub(r"\s*\(#\d+\)\s*$", "", subject).strip()
    m = re.match(r"^\[([^\]]{1,25})\]\s*(.+)$", subject) or re.match(r"^([a-z]+)(?:\([^)]*\))?!?:\s*(.+)$", subject)
    return (m.group(1).strip().lower(), m.group(2).strip()) if m else (None, subject)


def row(kind: str, rtype: str, repo: str, number: str, options: list[str], truth: str, prompt: str) -> dict:
    return {
        "type": rtype,
        "task": kind,
        "repo": repo,
        "number": number,
        "letters": [chr(65 + i) for i in range(len(options))],
        "truth": chr(65 + options.index(truth)),
        "truth_text": truth,
        "prompt": f"{prompt}{lettered(options)}\nAnswer with one letter.",
    }


def main() -> None:
    outcomes_dir, risk_rows_file, out = sys.argv[1:4]
    rng = random.Random(1)
    prs = []  # every merged PR of every repo: repo, number, date, subject
    for f in sorted(Path(outcomes_dir).glob("*.json")):
        data = json.loads(f.read_text())
        repo = f.stem.replace("__", "/")
        prs += [
            {"repo": repo, "number": n, "date": m["date"], "subject": m["subject"]} for n, m in data["meta"].items()
        ]
    by_repo: dict[str, list[dict]] = {}
    for pr in prs:
        pr["prefix"], pr["title"] = split_prefix(pr["subject"])
        by_repo.setdefault(pr["repo"], []).append(pr)

    kind_pool: dict[str, list[dict]] = {}
    for pr in prs:
        if pr["repo"] in KIND_REPOS and pr["prefix"] in PREFIX_TO_KIND:
            kind_pool.setdefault(PREFIX_TO_KIND[pr["prefix"]], []).append(pr)
    kind_sample = [p for k in kind_pool for p in rng.sample(kind_pool[k], min(len(kind_pool[k]), PER_KIND // 4))]
    ray_pool = [p for p in by_repo["ray-project/ray"] if p["prefix"] in RAY_PARTS]
    ray_by: dict[str, list[dict]] = {}
    for p in ray_pool:
        ray_by.setdefault(p["prefix"], []).append(p)
    ray_sample = [p for k in ray_by for p in rng.sample(ray_by[k], min(len(ray_by[k]), PER_KIND // len(ray_by) + 1))]
    general = rng.sample([p for p in prs if len(p["title"]) > 15], 6 * PER_KIND)
    risk_rows = json.loads(Path(risk_rows_file).read_text())
    long_pool = [r for r in risk_rows if r["task"] == "risk" and r["lines"] > 300]
    long_sample = rng.sample(long_pool, min(60, len(long_pool)))

    wanted = {(p["repo"], p["number"]) for p in kind_sample + ray_sample + general}
    wanted |= {(r["repo"], str(r["number"])) for r in long_sample}

    def get(key):
        return key, pr_diff(*key)

    with cf.ThreadPoolExecutor(16) as pool:
        diffs = {k: d for k, d in pool.map(get, sorted(wanted)) if d}
    print(f"diffs fetched {len(diffs)}/{len(wanted)}")

    rows = []
    names = list(KINDS)
    for pr in kind_sample:
        diff = diffs.get((pr["repo"], pr["number"]))
        if diff:
            truth = PREFIX_TO_KIND[pr["prefix"]]
            options = rng.sample([n for n in names if n != truth], 4) + [truth]
            rng.shuffle(options)
            rows.append(
                row(
                    "change_type_other",
                    "choice",
                    pr["repo"],
                    pr["number"],
                    options,
                    truth,
                    f"You sort pull requests for {pr['repo']}.\n\n{pr_view(pr['repo'], changed(diff), diff, pr['title'])}"
                    "Question: What kind of change is this pull request mainly?\n",
                )
            )
    for pr in ray_sample:
        diff = diffs.get((pr["repo"], pr["number"]))
        if diff:
            truth = RAY_PARTS[pr["prefix"]]
            options = rng.sample([v for v in RAY_PARTS.values() if v != truth], 4) + [truth]
            rng.shuffle(options)
            rows.append(
                row(
                    "ray_component",
                    "choice",
                    pr["repo"],
                    pr["number"],
                    options,
                    truth,
                    f"You route pull requests for ray-project/ray to the right maintainers.\n\n"
                    f"{pr_view(pr['repo'], changed(diff), diff, pr['title'])}"
                    "Question: Which part of Ray does this pull request belong to?\n",
                )
            )

    jobs = iter(p for p in general if (p["repo"], p["number"]) in diffs)
    for kind, n_options, count in (("title_match", 5, PER_KIND), ("title_match_10", 10, PER_KIND // 2)):
        for pr in [next(jobs) for _ in range(count)]:
            diff = diffs[(pr["repo"], pr["number"])]
            day = dt.date.fromisoformat(pr["date"])
            near = [
                p["title"]
                for p in by_repo[pr["repo"]]
                if p["number"] != pr["number"] and abs((dt.date.fromisoformat(p["date"]) - day).days) <= 30
            ]
            options = rng.sample(sorted(set(near) - {pr["title"]}), n_options - 1) + [pr["title"]]
            rng.shuffle(options)
            rows.append(
                row(
                    kind,
                    "choice",
                    pr["repo"],
                    pr["number"],
                    options,
                    pr["title"],
                    f"You check pull requests for {pr['repo']}.\n\n{pr_view(pr['repo'], changed(diff), diff, None)}"
                    "Question: Which title was written for this pull request?\n",
                )
            )
    for i, pr in enumerate([next(jobs) for _ in range(PER_KIND)]):
        diff = diffs[(pr["repo"], pr["number"])]
        shown = (
            pr["title"]
            if i % 2 == 0
            else rng.choice([p["title"] for p in by_repo[pr["repo"]] if p["number"] != pr["number"]])
        )
        options = ["No, it describes a different change", "Yes, it describes this change"]
        rows.append(
            row(
                "title_describes",
                "noul",
                pr["repo"],
                pr["number"],
                options,
                options[i % 2 == 0],
                f"You check pull requests for {pr['repo']}.\n\n{pr_view(pr['repo'], changed(diff), diff, None)}"
                f"Proposed title: {shown}\n\nQuestion: Does this title describe this pull request?\n",
            )
        )
    for pr in [next(jobs) for _ in range(PER_KIND)]:
        diff = diffs[(pr["repo"], pr["number"])]
        files = changed(diff)
        lines = sum(f["add"] + f["del"] for f in files)
        truth = next(name for name, limit in SIZES if lines < limit)
        rows.append(
            row(
                "size_level",
                "score",
                pr["repo"],
                pr["number"],
                [s for s, _ in SIZES],
                truth,
                f"You sort pull requests for {pr['repo']}.\n\n{pr_view(pr['repo'], [], diff, pr['title'])}"
                "Question: How big is this pull request, counting added and removed lines?\n",
            )
        )
    for pr in general:
        if sum(r["task"] == "most_changed_file" for r in rows) >= PER_KIND:
            break
        diff = diffs.get((pr["repo"], pr["number"]))
        files = sorted(changed(diff), key=lambda f: -(f["add"] + f["del"])) if diff else []
        if len(files) < 5 or files[0]["add"] + files[0]["del"] == files[1]["add"] + files[1]["del"]:
            continue
        options = [f["path"] for f in rng.sample(files[1:], 4)] + [files[0]["path"]]
        rng.shuffle(options)
        rows.append(
            row(
                "most_changed_file",
                "choice",
                pr["repo"],
                pr["number"],
                options,
                files[0]["path"],
                f"You review pull requests for {pr['repo']}.\n\n{pr_view(pr['repo'], [], diff, pr['title'])}"
                "Question: Which file does this pull request change the most (added plus removed lines)?\n",
            )
        )
    for r in long_sample:
        diff = diffs.get((r["repo"], str(r["number"])))
        if not diff or len(diff) <= DIFF_CHARS:
            continue
        for kind, chars in (("risk_cut_12k", DIFF_CHARS), ("risk_cut_40k", LONG_DIFF_CHARS)):
            prompt = risk_prompt(r["repo"], pr_view(r["repo"], changed(diff), diff, r["title"], chars))
            rows.append(
                {k: v for k, v in r.items() if k not in ("task", "prompt")}
                | {"type": "noul", "task": kind, "letters": ["A", "B"], "prompt": prompt}
            )

    Path(f"{out}/heldout_rows.json").write_text(json.dumps(rows))
    for task, n in Counter(r["task"] for r in rows).items():
        print(task, n, Counter(r["truth"] for r in rows if r["task"] == task).most_common())


if __name__ == "__main__":
    main()
