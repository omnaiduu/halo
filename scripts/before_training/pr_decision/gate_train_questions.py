"""Build the pilot's training rows: many PR question kinds whose answers come from git, worded several ways.

Every kind and repo the held-out tests use stays out: the title, size, most-changed-file and component kinds, and
every PR of vllm, transformers, deno, vite, next.js, sglang and ray. Rows are chat messages whose reply is one letter.
Risk takes up to RISK_BAD_PER_REPO bad PRs from each repo, each with two safe PRs of the same repo and fortnight, so
no single repo (PyTorch reverts about 1,500) decides what risky looks like. Risky, safe and the title shown come from
gate_labels.py, the same as the eval.

Usage: python3 gate_train_questions.py <outcomes_dir> <heldout_rows.json> <out_dir>
"""

import concurrent.futures as cf
import json
import random
import re
import sys
from collections import Counter
from itertools import zip_longest
from pathlib import Path

from gate_heldout_questions import KINDS, PREFIX_TO_KIND, split_prefix
from gate_labels import HELD_OUT_REPOS, SAFE_PER_RISKY, pair_safe, risk_title
from gate_typed_questions import DIFF_CHARS, LISTED_FILES, changed, lettered, pr_diff, pr_view

PER_KIND = 90
CHANGE_ROWS = 900
RISK_BAD_PER_REPO = 200
ROLES = [
    "You sort pull requests for {repo}.",
    "You help maintainers of {repo} triage incoming pull requests.",
    "You are the first reviewer for {repo}. Read the pull request and answer the question.",
    "A company that builds {repo} asks you a question about one pull request.",
]
ENDINGS = ["Answer with one letter.", "Reply with the letter only.", "Give only the letter of your answer."]
LANGUAGES = {
    "Python": (".py", ".pyi"),
    "TypeScript": (".ts", ".tsx"),
    "JavaScript": (".js", ".jsx", ".mjs", ".cjs"),
    "Rust": (".rs",),
    "Go": (".go",),
    "Markdown or other docs": (".md", ".mdx", ".rst", ".txt"),
    "YAML or other config": (".yml", ".yaml", ".toml", ".json", ".cfg", ".ini"),
    "C or C++": (".c", ".cc", ".cpp", ".h", ".hpp", ".cu", ".cuh"),
    "CSS or HTML": (".css", ".scss", ".html"),
    "Shell": (".sh", ".bash"),
}
PATH_KINDS = {  # yes/no kinds read from the changed paths: question wordings, then the path test
    "touches_tests": (
        ["Does this pull request change any test files?", "Are tests added or edited in this pull request?"],
        lambda p: bool(
            re.search(r"(^|/)(tests?|__tests__|spec|testing)(/|$)|(^|/)test_[^/]*$|_test\.\w+$|\.(test|spec)\.\w+$", p)
        ),
    ),
    "touches_docs": (
        ["Does this pull request change documentation?", "Are any docs files edited here?"],
        lambda p: bool(re.search(r"(^|/)docs?(/|$)|\.(md|mdx|rst)$", p, re.I)),
    ),
    "touches_ci": (
        ["Does this pull request change CI or build automation?", "Does it edit the CI pipeline or workflow files?"],
        lambda p: bool(re.search(r"^(\.github/|\.circleci/|\.buildkite/|\.gitlab-ci|Jenkinsfile|azure-pipelines)", p)),
    ),
    "touches_dependencies": (
        ["Does this pull request change dependencies or lock files?", "Are package versions or lock files edited?"],
        lambda p: bool(
            re.search(
                r"(^|/)(requirements[^/]*\.txt|pyproject\.toml|setup\.py|package\.json|Cargo\.(toml|lock)|"
                r"go\.(mod|sum)|uv\.lock|poetry\.lock|yarn\.lock|pnpm-lock\.yaml|package-lock\.json)$",
                p,
            )
        ),
    ),
}
FILE_COUNTS = [
    (["one file", "a single file"], 2),
    (["two or three files", "2 to 3 files"], 4),
    (["four to nine files", "4 to 9 files"], 10),
    (["ten or more files", "10 files or more"], 10**9),
]
BALANCE = [
    ("mostly adds lines (at least twice as many added as removed)", lambda a, d: a >= 2 * d and a > 0),
    ("mostly removes lines (at least twice as many removed as added)", lambda a, d: d >= 2 * a and d > 0),
    ("adds and removes about the same (neither is twice the other)", lambda a, d: a < 2 * d and d < 2 * a),
]
TRAIN_PREFIX_TO_KIND = {**PREFIX_TO_KIND, "ref": "a refactor with no behavior change"}  # Sentry, PostHog
RISK_LEVELS = [
    ["low: it will need no follow-up", "medium: it will need a follow-up fix", "high: it will be reverted"],
    ["none: it can merge as is", "some: a later fix will touch it", "a lot: it will be rolled back"],
]


def language(path: str) -> str | None:
    return next((name for name, exts in LANGUAGES.items() if path.lower().endswith(exts)), None)


def names_in(text: str, sign: str) -> set[str]:
    """Identifiers on the diff lines that start with `sign` ("+" added, "-" removed)."""
    lines = [ln[1:] for ln in text.split("\n") if ln.startswith(sign) and not ln.startswith(sign * 3)]
    return {w for ln in lines for w in re.findall(r"\b[A-Za-z_][A-Za-z0-9_]{6,30}\b", ln)}


def row(rng: random.Random, kind: str, pr: dict, context: str, question: str, options: list[str], truth: str) -> dict:
    """One chat row; `options` keep their order when ordered (a score), else the caller shuffles them first."""
    prompt = (
        f"{rng.choice(ROLES).format(repo=pr['repo'])}\n\n{context}Question: {question}\n"
        f"{lettered(options)}\n{rng.choice(ENDINGS)}"
    )
    letter = chr(65 + options.index(truth))
    return {
        "task": kind,
        "repo": pr["repo"],
        "number": pr["number"],
        "letters": [chr(65 + i) for i in range(len(options))],
        "truth": letter,
        "prompt": [{"role": "user", "content": prompt}, {"role": "assistant", "content": letter}],
    }


def yes_no(rng: random.Random, kind: str, pr: dict, context: str, question: str, answer: bool) -> dict:
    options = rng.choice([["No", "Yes"], ["Yes", "No"]])
    return row(rng, kind, pr, context, question, options, "Yes" if answer else "No")


def main() -> None:
    outcomes_dir, heldout_file, out = sys.argv[1:4]
    rng = random.Random(7)
    held_numbers = {(r.get("repo"), str(r["number"])) for r in json.loads(Path(heldout_file).read_text())}
    prs, outcomes, by_repo = [], {}, {}
    for f in sorted(Path(outcomes_dir).glob("*.json")):
        data = json.loads(f.read_text())
        repo = f.stem.replace("__", "/")
        if repo in HELD_OUT_REPOS:
            continue
        outcomes[repo] = data
        for n, m in data["meta"].items():
            if (repo, n) not in held_numbers:
                prefix, title = split_prefix(m["subject"])
                pr = {"repo": repo, "number": n, "date": m["date"], "prefix": prefix, "title": title}
                prs.append(pr)
                by_repo.setdefault(repo, []).append(pr)

    by_kind: dict[str, dict[str, list[dict]]] = {}
    for p in prs:
        if p["prefix"] in TRAIN_PREFIX_TO_KIND:
            by_kind.setdefault(TRAIN_PREFIX_TO_KIND[p["prefix"]], {}).setdefault(p["repo"], []).append(p)
    change_sample = []
    for _kind, repos in sorted(by_kind.items()):  # even over kinds, then over repos, so no repo's habits dominate
        pools = [rng.sample(v, len(v)) for _, v in sorted(repos.items())]
        change_sample += [pr for layer in zip_longest(*pools) for pr in layer if pr][: CHANGE_ROWS // len(by_kind)]
    risk_jobs = []  # (repo, number, level 0 safe / 1 fixed / 2 reverted, subject, the risky PR it is paired with)
    for repo in sorted(outcomes):
        data = outcomes[repo]
        held = {n for r, n in held_numbers if r == repo}
        risky = sorted(n for n in data["bad"] if n not in held and n in data["meta"])
        risky = rng.sample(risky, min(len(risky), RISK_BAD_PER_REPO))
        for n, safes in pair_safe(data, risky, rng, held).items():
            risk_jobs.append((repo, n, 2 if data["bad"][n][0] == "reverted" else 1, data["meta"][n]["subject"], n))
            risk_jobs += [(repo, s, 0, data["meta"][s]["subject"], n) for s in safes]
    general = rng.sample(prs, 24 * PER_KIND)

    wanted = {(p["repo"], p["number"]) for p in change_sample + general} | {(j[0], j[1]) for j in risk_jobs}

    def get(key):
        return key, pr_diff(*key)

    with cf.ThreadPoolExecutor(16) as pool:
        diffs = {k: d for k, d in pool.map(get, sorted(wanted)) if d}
    print(f"diffs fetched {len(diffs)}/{len(wanted)}")
    repo_paths: dict[str, set[str]] = {}
    for (repo, _), diff in diffs.items():
        repo_paths.setdefault(repo, set()).update(f["path"] for f in changed(diff))

    rows = []
    names = list(KINDS)
    for pr in change_sample:
        diff = diffs.get((pr["repo"], pr["number"]))
        if diff:
            truth = TRAIN_PREFIX_TO_KIND[pr["prefix"]]
            context = pr_view(pr["repo"], changed(diff), diff, pr["title"])
            if rng.random() < 0.35:
                asked = truth if rng.random() < 0.5 else rng.choice([n for n in names if n != truth])
                rows.append(
                    yes_no(rng, "is_change_kind", pr, context, f"Is this pull request mainly {asked}?", asked == truth)
                )
                continue
            options = rng.sample([n for n in names if n != truth], rng.randint(2, 5)) + [truth]
            rng.shuffle(options)
            question = rng.choice(
                ["What kind of change is this pull request mainly?", "Which best describes this change?"]
            )
            rows.append(
                row(
                    rng,
                    "change_type",
                    pr,
                    context,
                    question,
                    options,
                    truth,
                )
            )

    kept_safe: Counter = Counter()
    for repo, number, level, subject, of in risk_jobs:
        diff = diffs.get((repo, number))
        if not diff or level == 0 and kept_safe[(repo, of)] >= SAFE_PER_RISKY:
            continue
        kept_safe[(repo, of)] += level == 0
        pr = {"repo": repo, "number": number}
        context = pr_view(repo, changed(diff), diff, risk_title(subject))
        if rng.random() < 0.5:
            question = rng.choice(
                [
                    "Will this pull request be reverted or need a follow-up fix after it merges?",
                    "Does this pull request need extra attention before merge, because it will later be reverted or fixed?",
                ]
            )
            rows.append(yes_no(rng, "risk", pr, context, question, level > 0))
        else:
            levels = rng.choice(RISK_LEVELS)
            rows.append(
                row(
                    rng,
                    "risk_level",
                    pr,
                    context,
                    "How much attention does this pull request need?",
                    levels,
                    levels[level],
                )
            )

    pool_iter = iter(p for p in general if (p["repo"], p["number"]) in diffs)
    counts: Counter = Counter()

    def full(kind: str) -> bool:
        return counts[kind] >= PER_KIND

    for pr in pool_iter:
        diff = diffs[(pr["repo"], pr["number"])]
        files = changed(diff)
        if not files:
            continue
        title = pr["title"] if rng.random() < 0.7 else None
        context = pr_view(pr["repo"], files, diff, title)
        added, removed = sum(f["add"] for f in files), sum(f["del"] for f in files)
        choices = [
            k
            for k in [
                *PATH_KINDS,
                "main_language",
                "file_count",
                "line_balance",
                "file_not_changed",
                "adds_files",
                "deletes_files",
                "top_folder",
                "touches_folder",
                "renames_files",
                "over_n_lines",
                "added_identifier",
                "only_tests_or_docs",
            ]
            if not full(k)
        ]
        if not choices:
            break
        kind = rng.choice(choices)
        if kind in PATH_KINDS:
            questions, test = PATH_KINDS[kind]
            answer = any(test(f["path"]) for f in files)
            if answer and counts[kind + "_yes"] > PER_KIND // 2 or not answer and counts[kind + "_no"] > PER_KIND // 2:
                continue
            counts[kind + ("_yes" if answer else "_no")] += 1
            rows.append(yes_no(rng, kind, pr, context, rng.choice(questions), answer))
        elif kind in ("adds_files", "deletes_files"):
            mark = "new file mode" if kind == "adds_files" else "deleted file mode"
            answer = mark in diff[:DIFF_CHARS]
            if mark in diff[DIFF_CHARS:] and not answer:
                continue  # the mark is past the cut, so the shown text can't answer it
            question = (
                "Does this pull request add any new files?" if kind == "adds_files" else "Does it delete any file?"
            )
            rows.append(yes_no(rng, kind, pr, context, question, answer))
        elif kind == "main_language":
            weight = Counter()
            for f in files:
                if language(f["path"]):
                    weight[language(f["path"])] += f["add"] + f["del"]
            if not weight or weight.most_common(1)[0][1] < 0.6 * sum(weight.values()):
                continue
            truth = weight.most_common(1)[0][0]
            options = rng.sample([n for n in LANGUAGES if n != truth], rng.randint(2, 4)) + [truth]
            rng.shuffle(options)
            question = "Which language holds most of the changed lines?"
            rows.append(row(rng, kind, pr, context, question, options, truth))
        elif kind == "file_count":
            if len(diff) > DIFF_CHARS:
                continue  # the listing is hidden, so every file header must be in the shown diff
            names_of = [rng.choice(n) for n, _ in FILE_COUNTS]
            truth = names_of[next(i for i, (_, limit) in enumerate(FILE_COUNTS) if len(files) < limit)]
            rows.append(
                row(
                    rng,
                    kind,
                    pr,
                    pr_view(pr["repo"], [], diff, title),
                    "How many files does it change?",
                    names_of,
                    truth,
                )
            )
        elif kind == "line_balance":
            truth = next(name for name, test in BALANCE if test(added, removed))
            options = [name for name, _ in BALANCE]
            rng.shuffle(options)
            rows.append(
                row(
                    rng, kind, pr, context, "Does this pull request mostly add or mostly remove lines?", options, truth
                )
            )
        elif kind == "file_not_changed":
            pool = sorted(repo_paths[pr["repo"]] - {f["path"] for f in files})
            if len(files) < 3 or len(files) > LISTED_FILES or not pool:
                continue
            truth = rng.choice(pool)
            options = [f["path"] for f in rng.sample(files, min(len(files), rng.randint(2, 4)))] + [truth]
            rng.shuffle(options)
            rows.append(
                row(rng, kind, pr, context, "Which of these files does this pull request NOT change?", options, truth)
            )
        elif kind == "top_folder":
            weight = Counter()
            for f in files:
                weight[f["path"].split("/")[0] if "/" in f["path"] else "(the repository root)"] += f["add"] + f["del"]
            if len(weight) < 2 or weight.most_common(2)[1][1] == weight.most_common(1)[0][1]:
                continue
            truth = weight.most_common(1)[0][0]
            options = [d for d, _ in weight.most_common(rng.randint(2, 5))]
            rng.shuffle(options)
            question = "Which top-level folder has the most changed lines?"
            rows.append(row(rng, kind, pr, context, question, options, truth))
        elif kind == "touches_folder":
            folders = sorted({p.rsplit("/", 1)[0] for p in repo_paths[pr["repo"]] if "/" in p})
            mine = sorted({f["path"].rsplit("/", 1)[0] for f in files if "/" in f["path"]})
            if not mine or len(folders) < 5:
                continue
            asked = rng.choice(mine) if rng.random() < 0.5 else rng.choice(folders)
            answer = any(f["path"].startswith(asked + "/") for f in files)
            rows.append(
                yes_no(rng, kind, pr, context, f"Does this pull request change anything under {asked}/?", answer)
            )
        elif kind == "renames_files":
            answer = "rename from " in diff[:DIFF_CHARS]
            if "rename from " in diff[DIFF_CHARS:] and not answer or not answer and rng.random() < 0.7:
                continue  # few PRs rename, so most "no" rows are skipped to keep the answers balanced
            rows.append(yes_no(rng, kind, pr, context, "Does this pull request rename or move a file?", answer))
        elif kind == "over_n_lines":
            limit = rng.choice([20, 50, 100, 200, 500])
            question = f"Does this pull request change more than {limit} lines in total (added plus removed)?"
            rows.append(yes_no(rng, kind, pr, context, question, added + removed > limit))
        elif kind == "added_identifier":
            shown = diff[:DIFF_CHARS]
            mine = sorted(names_in(shown, "+") - names_in(shown, "-") - set(re.findall(r"\w+", diff[DIFF_CHARS:])))
            other = diffs[
                (
                    pr["repo"],
                    rng.choice([p["number"] for p in by_repo[pr["repo"]] if (pr["repo"], p["number"]) in diffs]),
                )
            ]
            foreign = sorted(names_in(other, "+") - set(re.findall(r"\w+", diff)))
            if not mine or len(foreign) < 4:
                continue
            truth = rng.choice(mine)
            options = rng.sample(foreign, rng.randint(2, 4)) + [truth]
            rng.shuffle(options)
            question = "Which of these names appears only in the lines this pull request adds?"
            rows.append(row(rng, kind, pr, context, question, options, truth))
        elif kind == "only_tests_or_docs":
            test, docs = PATH_KINDS["touches_tests"][1], PATH_KINDS["touches_docs"][1]
            answer = all(test(f["path"]) or docs(f["path"]) for f in files)
            if not answer and counts[kind + "_no"] > PER_KIND // 2:
                continue
            counts[kind + ("_yes" if answer else "_no")] += 1
            question = "Does this pull request change only tests or docs, with no other code?"
            rows.append(yes_no(rng, kind, pr, context, question, answer))
        else:
            continue
        counts[kind] += 1

    rng.shuffle(rows)
    Path(f"{out}/train_rows.jsonl").write_text("\n".join(json.dumps({"prompt": r["prompt"]}) for r in rows) + "\n")
    Path(f"{out}/train_meta.json").write_text(
        json.dumps([{k: v for k, v in r.items() if k != "prompt"} for r in rows])
    )
    print("rows", len(rows), "repos", Counter(r["repo"] for r in rows).most_common())
    for task, n in sorted(Counter(r["task"] for r in rows).items()):
        print(task, n, sorted(Counter(r["truth"] for r in rows if r["task"] == task).items()))


if __name__ == "__main__":
    main()
