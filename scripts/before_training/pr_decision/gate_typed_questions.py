"""Build typed (choice / score) PR questions whose answers come from git, for the no-thinking test.

change_type (choice): the author's title tag, hidden from the model.  team (choice): vLLM CODEOWNERS on the changed
lines.  risk_level (score): safe / named by a later fix / reverted, on the risk test's held-out repos.

Usage: python3 gate_typed_questions.py <vllm_bare_clone> <outcomes_dir> <out_dir>

Diffs come from GitHub's patch-diff host, or, when PR_GATE_CLONES names a folder of bare clones (owner__repo), from the
squash commit that merged the PR, which is the same diff.
"""

import concurrent.futures as cf
import fnmatch
import functools
import json
import os
import random
import re
import subprocess
import sys
import threading
import time
from collections import Counter
from pathlib import Path

import requests
from gate_labels import HELD_OUT_REPOS, SAFE_PER_RISKY, pair_safe, risk_title

DIFF_CHARS = 12000
LISTED_FILES = 50  # keeps big PRs under the training max_length instead of dropped
OPTIONS = 5
PER_TASK = 300
TEAM_SHARE = 0.7
CHANGE_TYPES = {  # the kind of change only; the area it touches is the team question
    "a bug fix": {"bugfix", "bug", "fix", "hotfix", "bug fix"},
    "CI, build or test infrastructure": {"ci", "ci/build", "build", "ci failure", "ci/testing", "test", "tests"},
    "documentation": {"doc", "docs", "documentation"},
    "a performance improvement": {"perf", "performance"},
    "support for a new or existing model": {"model", "new model", "models"},
    "a refactor with no behavior change": {"refactor", "cleanup"},
    "a new feature": {"feature", "feat"},
}
CLONES = os.environ.get("PR_GATE_CLONES")
SHA_LOCK = threading.Lock()
TAG_TO_TYPE = {tag: name for name, tags in CHANGE_TYPES.items() for tag in tags}
LEVELS = [
    "low: it will not need any follow-up",
    "medium: it will need a follow-up fix",
    "high: it will be reverted",
]


def fetch(url: str) -> str | None:
    for attempt in range(4):
        try:
            r = requests.get(url, timeout=60)
        except requests.RequestException:  # the proxy drops the odd connection
            time.sleep(2**attempt)
            continue
        if r.status_code == 200:
            return r.text
        if r.status_code in (403, 404):
            return None
        time.sleep(2**attempt)
    return None


@functools.cache
def _merge_commits(clone: str) -> dict[str, str]:
    """PR number -> the first-parent commit whose subject ends in "(#N)", as gate_outcomes.py reads them."""
    log = subprocess.run(
        ["git", "-C", clone, "log", "--first-parent", "HEAD", "--format=%H%x00%s"], capture_output=True, text=True
    ).stdout
    found = {}
    for line in log.split("\n")[:-1]:  # git ends records with \n; a subject may hold other line breaks
        sha, subject = line.split("\x00", 1)
        number = re.search(r"\(#(\d+)\)\s*$", subject)
        if number:
            found.setdefault(number.group(1), sha)  # the log runs newest first, so this keeps the latest
    return found


def pr_diff(repo: str, number: str | int) -> str | None:
    if not CLONES:
        return fetch(f"https://patch-diff.githubusercontent.com/raw/{repo}/pull/{number}.diff")
    clone = str(Path(CLONES) / repo.replace("/", "__"))
    with SHA_LOCK:
        sha = _merge_commits(clone).get(str(number))
    if sha is None:
        return None
    diff = subprocess.run(
        ["git", "-C", clone, "diff", "--no-color", "--no-ext-diff", f"{sha}^1", sha],
        capture_output=True,
        text=True,
        errors="replace",
    ).stdout
    return diff or None


def changed(diff: str) -> list[dict]:
    files = []
    for block in re.split(r"(?m)^diff --git ", diff)[1:]:
        lines = block.split("\n")
        names = re.match(r'"?a/(.*?)"? "?b/(.*?)"?$', lines[0])  # git quotes paths with spaces or odd bytes
        if not names:
            continue
        path = names.group(2)
        added = sum(line.startswith("+") and not line.startswith("+++") for line in lines)
        removed = sum(line.startswith("-") and not line.startswith("---") for line in lines)
        files.append({"path": path, "add": added, "del": removed})
    return files


def pr_view(repo: str, files: list[dict], diff: str, title: str | None, chars: int = DIFF_CHARS) -> str:
    """The PR as every question shows it. With no files, the listing is left out (kinds that count files)."""
    head = f"Repository: {repo}\n" + (f"Pull request title: {title}\n" if title else "")
    if files:
        added, removed = sum(f["add"] for f in files), sum(f["del"] for f in files)
        listing = "\n".join(f"  {f['path']} (+{f['add']} -{f['del']})" for f in files[:LISTED_FILES])
        if len(files) > LISTED_FILES:
            listing += f"\n  ... and {len(files) - LISTED_FILES} more files"
        head += f"\nChanged files ({len(files)} files, +{added} -{removed} in total):\n{listing}\n"
    return f"{head}\nDiff (may be cut):\n{diff[:chars]}\n\n"


def lettered(options: list[str]) -> str:
    return "\n".join(f"{chr(65 + i)}) {o}" for i, o in enumerate(options))


def tags_of(subject: str) -> tuple[list[str], str]:
    tags = [t.strip().lower() for t in re.findall(r"\[([^\]]+)\]", re.match(r"^((\[[^\]]+\]\s*)*)", subject).group(1))]
    rest = re.sub(r"^(\[[^\]]+\]\s*)+", "", subject)
    return tags, re.sub(r"\s*\(#\d+\)\s*$", "", rest).strip()


def codeowners(clone: str) -> list[str]:
    text = subprocess.run(
        ["git", "-C", clone, "show", "HEAD:.github/CODEOWNERS"], capture_output=True, text=True
    ).stdout
    return [line.split()[0] for line in text.splitlines() if line.strip() and not line.startswith("#")]


def owner_rule(path: str, rules: list[str]) -> str | None:
    hit = None
    for rule in rules:  # GitHub semantics: the last matching rule wins
        pattern = rule.lstrip("/").rstrip("/")
        if "*" in pattern:
            ok = fnmatch.fnmatch(path, pattern) or fnmatch.fnmatch(path, pattern + "/*")
        else:
            ok = path == pattern or path.startswith(pattern + "/")
        if ok:
            hit = rule
    return hit


def team_name(rule: str) -> str:
    words = re.sub(r"(?<=\w)\.\w+$", "", rule.strip("/").removeprefix("vllm/"))  # drop a file extension only
    words = re.sub(r"[/_.*]+", " ", words).strip()
    return f"the owners of {words}"


def related(a: str, b: str) -> bool:
    a, b = a.strip("/"), b.strip("/")
    return a == b or a.startswith(b + "/") or b.startswith(a + "/")


def main() -> None:
    clone, outcomes_dir, out = sys.argv[1:4]
    rng = random.Random(0)
    log = subprocess.run(
        [
            "git",
            "-C",
            clone,
            "log",
            "--first-parent",
            "HEAD",
            "--since",
            "2025-06-01",
            "--until",
            "2026-10-01",
            "--format=%cs%x00%s",
        ],
        capture_output=True,
        text=True,
    ).stdout.splitlines()
    prs = []
    for line in log:
        date, subject = line.split("\x00", 1)
        number = re.search(r"\(#(\d+)\)\s*$", subject)
        if number:
            tags, title = tags_of(subject)
            prs.append({"number": number.group(1), "date": date, "tags": tags, "title": title})

    # change_type: exactly one known type among the tags, no vague tags
    typed = []
    for pr in prs:
        kinds = {TAG_TO_TYPE[t] for t in pr["tags"] if t in TAG_TO_TYPE}
        if len(kinds) == 1 and len(pr["tags"]) == 1:  # one tag: the author named one kind and nothing else
            typed.append({**pr, "truth": kinds.pop(), "all_kinds": {TAG_TO_TYPE.get(t) for t in pr["tags"]}})
    print("change_type candidates", len(typed), Counter(p["truth"] for p in typed).most_common())
    by_kind: dict[str, list[dict]] = {}
    for pr in typed:
        by_kind.setdefault(pr["truth"], []).append(pr)
    change_sample = []
    for kind in by_kind:  # balance the classes so "always bug fix" can't score well
        change_sample += rng.sample(by_kind[kind], min(len(by_kind[kind]), PER_TASK // len(by_kind)))

    team_pool = rng.sample(prs, 1500)
    rules = codeowners(clone)
    level_jobs = []  # (repo, number, level, subject, the risky PR it is paired with)
    for repo in HELD_OUT_REPOS:
        data = json.loads(Path(f"{outcomes_dir}/{repo.replace('/', '__')}.json").read_text())
        for n, safes in pair_safe(data, sorted(data["bad"], key=int), rng).items():
            level_jobs.append((repo, n, 2 if data["bad"][n][0] == "reverted" else 1, data["meta"][n]["subject"], n))
            level_jobs += [(repo, g, 0, data["meta"][g]["subject"], n) for g in safes]

    wanted = {("vllm-project/vllm", p["number"]) for p in change_sample + team_pool}
    wanted |= {(repo, n) for repo, n, *_ in level_jobs}

    def get(key):
        repo, n = key
        return key, pr_diff(repo, n)

    with cf.ThreadPoolExecutor(16) as pool:
        diffs = {k: d for k, d in pool.map(get, sorted(wanted)) if d}
    print(f"diffs fetched {len(diffs)}/{len(wanted)}")

    rows = []
    names = list(CHANGE_TYPES)
    for pr in change_sample:
        diff = diffs.get(("vllm-project/vllm", pr["number"]))
        if not diff:
            continue
        others = [n for n in names if n not in pr["all_kinds"]]
        options = rng.sample(others, OPTIONS - 1) + [pr["truth"]]
        rng.shuffle(options)
        view = pr_view("vllm-project/vllm", changed(diff), diff, pr["title"])
        rows.append(
            {
                "type": "choice",
                "task": "change_type",
                "repo": "vllm-project/vllm",
                "number": pr["number"],
                "letters": [chr(65 + i) for i in range(OPTIONS)],
                "truth": chr(65 + options.index(pr["truth"])),
                "truth_text": pr["truth"],
                "prompt": "You sort pull requests for vllm-project/vllm so each one reaches the right reviewers.\n\n"
                f"{view}Question: What kind of change is this pull request mainly?\n{lettered(options)}\n"
                "Answer with one letter.",
            }
        )

    team_rows = 0
    for pr in team_pool:
        if team_rows >= PER_TASK:
            break
        diff = diffs.get(("vllm-project/vllm", pr["number"]))
        if not diff:
            continue
        files = changed(diff)
        weight = Counter()
        for f in files:
            weight[owner_rule(f["path"], rules)] += f["add"] + f["del"]
        total = sum(weight.values())
        top, share = weight.most_common(1)[0] if weight else (None, 0)
        if top is None or total == 0 or share / total < TEAM_SHARE:
            continue
        distractors = [r for r in dict.fromkeys(rules) if not related(r, top) and team_name(r) != team_name(top)]
        options = [team_name(r) for r in rng.sample(distractors, OPTIONS - 1)] + [team_name(top)]
        rng.shuffle(options)
        view = pr_view("vllm-project/vllm", files, diff, pr["title"])
        rows.append(
            {
                "type": "choice",
                "task": "team",
                "repo": "vllm-project/vllm",
                "number": pr["number"],
                "letters": [chr(65 + i) for i in range(OPTIONS)],
                "truth": chr(65 + options.index(team_name(top))),
                "truth_text": team_name(top),
                "prompt": "You route pull requests for vllm-project/vllm to the team that owns the code they change.\n\n"
                f"{view}Question: Which team should review this pull request?\n{lettered(options)}\n"
                "Answer with one letter.",
            }
        )
        team_rows += 1

    kept_safe: Counter = Counter()
    for repo, n, level, subject, of in level_jobs:
        diff = diffs.get((repo, n))
        if not diff or level == 0 and kept_safe[(repo, of)] >= SAFE_PER_RISKY:
            continue
        kept_safe[(repo, of)] += level == 0
        files = changed(diff)
        title = risk_title(subject)
        view = pr_view(repo, files, diff, title)
        rows.append(
            {
                "type": "score",
                "task": "risk_level",
                "repo": repo,
                "number": n,
                "letters": ["A", "B", "C"],
                "truth": "ABC"[level],
                "truth_text": LEVELS[level],
                "title": title,
                "files": len(files),
                "lines": sum(f["add"] + f["del"] for f in files),
                "prompt": f"You gate pull requests for {repo} before merge.\n\n{view}"
                f"Question: How risky is this pull request?\n{lettered(LEVELS)}\nAnswer with one letter.",
            }
        )

    Path(f"{out}/typed_rows.json").write_text(json.dumps(rows))
    for task in ("change_type", "team", "risk_level"):
        sub = [r for r in rows if r["task"] == task]
        print(task, len(sub), Counter(r["truth_text"] for r in sub).most_common(4))


if __name__ == "__main__":
    main()
