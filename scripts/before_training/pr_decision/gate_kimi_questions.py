"""Turn Kimi's PR labels into training and eval rows and add them to the bundle in <work_dir>.

Four question kinds (kimi_public_api, kimi_behavior, kimi_component, kimi_review_effort), each worded three ways, with
shuffled options (review effort keeps its low-to-high order). Rows carry "source": "kimi"; the bundle's existing rows
get "source": "git", so the eval reports the two apart. Re-running replaces the earlier kimi rows. Rewrites
eval_rows.json, train/train_rows.jsonl, train/train_meta.json and SHA256SUMS.

Usage: PR_GATE_CLONES=<clones dir> python3 gate_kimi_questions.py <labels_dir> <work_dir>
"""

import json
import random
import subprocess
import sys
from collections import Counter
from pathlib import Path

from gate_kimi_labels import merge_description
from gate_labels import risk_title
from gate_train_questions import ENDINGS, ROLES
from gate_typed_questions import CLONES, changed, lettered, pr_diff, pr_view

SEED = 5
SOURCE_FILES = ("eval_rows.json", "train/train_rows.jsonl", "chat_template.jinja")
QUESTIONS = {
    "kimi_public_api": [
        "Would code that calls or imports this project have to change because of this pull request?",
        "Does this pull request change what users of the project call or import: functions, options, flags, config, types or exports?",
        "Is the public interface of this project different after this pull request?",
    ],
    "kimi_behavior": [
        "What does this pull request mainly do?",
        "Which description fits this pull request best?",
        "How would you classify the effect of this pull request on running code?",
    ],
    "kimi_component": [
        "Which part of the project does this pull request mainly belong to?",
        "Which component's maintainers should review this pull request?",
        "Where in the project does this pull request make its main change?",
    ],
    "kimi_review_effort": [
        "How much careful review does this pull request need?",
        "How much attention should a maintainer give this pull request before approving it?",
        "What review effort fits this pull request?",
    ],
}
BEHAVIOR_TEXT = {
    "behavior_change": ["It changes runtime behavior", "Users can observe a different behavior"],
    "refactor_only": [
        "It reorganizes or maintains code with the same behavior",
        "A refactor or maintenance, same behavior",
    ],
    "docs_or_tests_only": ["It changes only docs or tests", "Only documentation or tests are touched"],
}
EFFORT_TEXT = {
    "low": ["Low: a quick skim is enough", "Low"],
    "medium": ["Medium: read it carefully", "Medium"],
    "high": ["High: a deep dive from a senior reviewer", "High"],
}
YES_NO = (["No", "Yes"], ["Yes", "No"])


def options_for(kind: str, label: dict, components: dict, rng: random.Random) -> tuple[list[str], str]:
    """The options in the order shown and the true one's text."""
    if kind == "kimi_public_api":
        return list(rng.choice(YES_NO)), "Yes" if label["public_api_change"] == "yes" else "No"
    if kind == "kimi_review_effort":
        wording = rng.randrange(2)
        return [EFFORT_TEXT[k][wording] for k in EFFORT_TEXT], EFFORT_TEXT[label["review_effort"]][wording]
    if kind == "kimi_behavior":
        wording = rng.randrange(2)
        options = [BEHAVIOR_TEXT[k][wording] for k in BEHAVIOR_TEXT]
        rng.shuffle(options)
        return options, BEHAVIOR_TEXT[label["behavior_change"]][wording]
    options = list(components.values())
    rng.shuffle(options)
    return options, components[label["component"]]


def build_row(kind: str, label: dict, context: str, components: dict, rng: random.Random) -> dict:
    options, truth = options_for(kind, label, components, rng)
    question = rng.choice(QUESTIONS[kind])
    prompt = (
        f"{rng.choice(ROLES).format(repo=label['repo'])}\n\n{context}Question: {question}\n"
        f"{lettered(options)}\n{rng.choice(ENDINGS)}"
    )
    return {
        "type": "choice",
        "task": kind,
        "source": "kimi",
        "split": label["split"],
        "repo": label["repo"],
        "number": label["number"],
        "letters": [chr(65 + i) for i in range(len(options))],
        "truth": chr(65 + options.index(truth)),
        "truth_text": truth,
        "prompt": prompt,
    }


def kimi_rows(labels_dir: Path) -> list[dict]:
    components = json.loads((labels_dir / "components.json").read_text())
    labels = [json.loads(line) for line in (labels_dir / "labels.jsonl").read_text().splitlines()]
    rng = random.Random(SEED)
    rows = []
    for label in labels:
        diff = pr_diff(label["repo"], label["number"])
        if not diff:
            raise SystemExit(f"diff of {label['repo']}#{label['number']} is gone; rerun the labels")
        view = pr_view(label["repo"], changed(diff), diff, risk_title(label["title"]))
        context = f"{view}Description:\n{merge_description(str(Path(CLONES) / label['repo'].replace('/', '__')), label['sha'])}\n\n"
        for kind in QUESTIONS:
            rows.append(build_row(kind, label, context, components[label["repo"]], rng))
    return rows


def main() -> None:
    labels_dir, work = Path(sys.argv[1]), Path(sys.argv[2])
    if not CLONES:
        raise SystemExit("set PR_GATE_CLONES to the folder of bare clones")
    rows = kimi_rows(labels_dir)
    eval_old = [r for r in json.loads((work / "eval_rows.json").read_text()) if r.get("source") != "kimi"]
    eval_rows = [{**r, "source": r.get("source", "git")} for r in eval_old] + [r for r in rows if r["split"] == "eval"]
    meta_old = json.loads((work / "train/train_meta.json").read_text())
    prompts = [json.loads(line) for line in (work / "train/train_rows.jsonl").read_text().splitlines()]
    keep = [(m, p) for m, p in zip(meta_old, prompts, strict=True) if m.get("source") != "kimi"]
    new = [
        (
            {k: v for k, v in r.items() if k not in ("prompt", "type", "split", "truth_text")},
            {"prompt": [{"role": "user", "content": r["prompt"]}, {"role": "assistant", "content": r["truth"]}]},
        )
        for r in rows
        if r["split"] == "train"
    ]
    merged = [({**m, "source": m.get("source", "git")}, p) for m, p in keep] + new
    random.Random(SEED).shuffle(merged)
    (work / "eval_rows.json").write_text(json.dumps(eval_rows))
    (work / "train/train_rows.jsonl").write_text("\n".join(json.dumps(p) for _, p in merged) + "\n")
    (work / "train/train_meta.json").write_text(json.dumps([m for m, _ in merged]))
    sums = subprocess.run(["sha256sum", *SOURCE_FILES], cwd=work, capture_output=True, text=True, check=True).stdout
    (work / "SHA256SUMS").write_text(sums)
    for name, rs in (("eval", eval_rows), ("train", [m for m, _ in merged])):
        print(name, len(rs), dict(Counter(r["source"] for r in rs)))
        for kind in QUESTIONS:
            sub = [r for r in rs if r["task"] == kind]
            print(
                " ",
                kind,
                len(sub),
                dict(Counter(r["repo"] for r in sub)),
                sorted(Counter(r["truth"] for r in sub).items()),
            )


if __name__ == "__main__":
    main()
