"""Label judgment questions about merged PRs with one model (Kimi K3.1 Pro), for training rows and an eval slice.

Per repo it first has the model describe 6 components in words from the repo's top-level tree (stored once in
components.json); then one JSON answer per PR: public_api_change, behavior_change, component, review_effort.
Training PRs come from the training-only repos and never from the eval set; eval PRs come from HELD_OUT_REPOS.
Resumable: labels.jsonl keeps every answer, and the run stops when the spend reaches --budget.

Usage: PR_GATE_CLONES=<clones dir> python3 gate_kimi_labels.py <outcomes_dir> <eval_rows.json> <out_dir>
       [--train 1500] [--eval 300] [--budget 14]
"""

import argparse
import concurrent.futures as cf
import json
import logging
import os
import random
import re
import subprocess
import threading
import time
from collections import Counter
from pathlib import Path

import requests
from gate_labels import HELD_OUT_REPOS
from gate_typed_questions import CLONES, changed, pr_diff, pr_view

logger = logging.getLogger(__name__)

ENDPOINTS = (
    "https://inference.baseten.co/v1/chat/completions",
    "https://api.tokenfactory.nebius.com/v1/chat/completions",
)
MODEL = "moonshotai/Kimi-K3.1-Pro"
PRICE_IN, PRICE_OUT = 2 / 1e6, 10 / 1e6
PARALLEL = 4
DESC_CHARS = 1500
EFFORTS = ("low", "medium", "high")
BEHAVIOR = ("behavior_change", "refactor_only", "docs_or_tests_only")
SPEND_LOCK = threading.Lock()


class Spend:
    """Dollars spent so far, from the `usage` of each reply."""

    def __init__(self, cap: float):
        self.cap, self.total = cap, 0.0

    def add(self, usage: dict) -> None:
        with SPEND_LOCK:
            self.total += usage.get("prompt_tokens", 0) * PRICE_IN + usage.get("completion_tokens", 0) * PRICE_OUT

    def exhausted(self) -> bool:
        return self.total >= self.cap


def ask(prompt: str, spend: Spend, max_tokens: int = 3000) -> dict:
    """One JSON reply; retries with backoff (rate limits), moves to the second endpoint after repeated failures."""
    body = {
        "model": MODEL,
        "temperature": 0,
        "max_tokens": max_tokens,
        "reasoning_effort": "low",
        "messages": [{"role": "user", "content": prompt}],
    }
    last = ""
    for attempt in range(8):
        index = 0 if attempt < 4 or not os.environ.get("NEBIUS_TOKEN_FACTORY_KEY") else 1
        url = ENDPOINTS[index]
        api_key = os.environ[("BASETEN_API_KEY", "NEBIUS_TOKEN_FACTORY_KEY")[index]]
        try:
            r = requests.post(url, headers={"Authorization": f"Bearer {api_key}"}, json=body, timeout=400)
            if r.status_code == 200:
                reply = r.json()
                spend.add(reply.get("usage", {}))
                found = re.search(r"\{.*\}", reply["choices"][0]["message"].get("content") or "", re.S)
                if found:
                    return json.loads(found.group(0))
                last = "no JSON in reply"
            else:
                last = f"HTTP {r.status_code}"
        except (requests.RequestException, ValueError, KeyError) as e:
            last = repr(e)[:100]
        time.sleep(min(60, 2 ** (attempt % 4 + 1)))
    raise RuntimeError(f"Kimi call failed after retries: {last}")


def tree_listing(clone: str) -> str:
    out = subprocess.run(
        ["git", "-C", clone, "ls-tree", "-r", "--name-only", "HEAD"], capture_output=True, text=True, check=True
    ).stdout
    top = Counter("/".join(p.split("/")[:2]) for p in out.splitlines())
    return "\n".join(f"{name} ({n} files)" for name, n in top.most_common(120))


def describe_components(repo: str, clone: str, spend: Spend) -> dict[str, str]:
    prompt = (
        f"Repository {repo}. Its folders, with file counts:\n{tree_listing(clone)}\n\n"
        "Split the project into 6 components a maintainer would route pull requests by. Reply with ONE JSON object "
        "mapping a short snake_case key to a one-sentence description in plain words (what the component does; "
        "no folder names). The last component must be docs, tests, CI, packaging and repo tooling. Every pull "
        "request must fit one component."
    )
    parts = ask(prompt, spend)
    if len(parts) != 6 or not all(isinstance(v, str) for v in parts.values()):
        raise ValueError(f"{repo}: expected 6 components, got {parts}")
    return parts


def label_prompt(repo: str, components: dict[str, str], letters: list[str], pr: dict) -> str:
    comps = "\n".join(f"  {k}: {components[k]}" for k in letters)
    view = pr_view(repo, changed(pr["diff"]), pr["diff"], pr["title"])
    return (
        "You are judging a merged pull request. Reply with ONE JSON object only, with exactly these keys.\n\n"
        "public_api_change (yes|no): would code that calls or imports this project (functions, options, flags, "
        "config, types, exports) have to change or behave differently?\n"
        "behavior_change (behavior_change|refactor_only|docs_or_tests_only): behavior_change = runtime behavior "
        "differs; refactor_only = same behavior, code reorganized or maintenance; docs_or_tests_only = only docs "
        "or tests changed.\n"
        f"component (one of):\n{comps}\n"
        "review_effort (low|medium|high): how much careful review does it need?\n\n"
        f"{view}Description:\n{pr['description']}\n"
    )


def merge_description(clone: str, sha: str) -> str:
    body = subprocess.run(
        ["git", "-C", clone, "show", "-s", "--format=%b", sha], capture_output=True, text=True, errors="replace"
    ).stdout
    return body.strip()[:DESC_CHARS]


def candidates(
    outcomes_dir: Path, eval_numbers: set[tuple[str, str]], held_out: bool, rng: random.Random
) -> list[dict]:
    """Shuffled PRs, taken round-robin over repos so no repo dominates; their merge commit titles and shas."""
    pools = []
    for f in sorted(outcomes_dir.glob("*.json")):
        data = json.loads(f.read_text())
        if (data["repo"] in HELD_OUT_REPOS) != held_out:
            continue
        prs = [
            {"repo": data["repo"], "number": n, "sha": m["sha"], "title": m["subject"]}
            for n, m in data["meta"].items()
            if held_out or (data["repo"], n) not in eval_numbers
        ]
        pools.append(rng.sample(prs, len(prs)))
    return round_robin(pools)


def round_robin(pools: list[list[dict]]) -> list[dict]:
    out, i = [], 0
    while any(i < len(p) for p in pools):
        out += [p[i] for p in pools if i < len(p)]
        i += 1
    return out


def label_pr(pr: dict, components: dict[str, dict[str, str]], spend: Spend, rng_seed: int) -> dict | None:
    """The model's answers for one PR, with the component keys in the order shown; None when the diff is missing."""
    clone = str(Path(CLONES) / pr["repo"].replace("/", "__"))
    diff = pr_diff(pr["repo"], pr["number"])
    if not diff:
        return None
    pr = pr | {"diff": diff, "description": merge_description(clone, pr["sha"])}
    comps = components[pr["repo"]]
    letters = list(comps)
    random.Random(rng_seed).shuffle(letters)
    answer = ask(label_prompt(pr["repo"], comps, letters, pr), spend)
    api, behavior, component, effort = (
        str(answer.get(k, "")).lower().strip()
        for k in ("public_api_change", "behavior_change", "component", "review_effort")
    )
    if api not in ("yes", "no") or behavior not in BEHAVIOR or component not in comps or effort not in EFFORTS:
        return None
    return {
        "repo": pr["repo"],
        "number": pr["number"],
        "sha": pr["sha"],
        "title": pr["title"],
        "public_api_change": api,
        "behavior_change": behavior,
        "component": component,
        "review_effort": effort,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("outcomes_dir")
    ap.add_argument("eval_rows")
    ap.add_argument("out_dir")
    ap.add_argument("--train", type=int, default=1500)
    ap.add_argument("--eval", type=int, default=300)
    ap.add_argument("--budget", type=float, default=14.0)
    args = ap.parse_args()
    if not CLONES:
        raise SystemExit("set PR_GATE_CLONES to the folder of bare clones")
    logging.basicConfig(level=logging.INFO)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    spend = Spend(args.budget)
    spend_file = out / "spend.json"
    if spend_file.exists():
        spend.total = json.loads(spend_file.read_text())["dollars"]
    rng = random.Random(11)
    eval_numbers = {(r["repo"], str(r["number"])) for r in json.loads(Path(args.eval_rows).read_text()) if "repo" in r}
    outcomes = Path(args.outcomes_dir)
    plan = {
        "train": (candidates(outcomes, eval_numbers, False, rng), args.train),
        "eval": (candidates(outcomes, eval_numbers, True, rng), args.eval),
    }
    comp_file, label_file = out / "components.json", out / "labels.jsonl"
    components = json.loads(comp_file.read_text()) if comp_file.exists() else {}
    for repo in sorted({pr["repo"] for prs, _ in plan.values() for pr in prs} - set(components)):
        components[repo] = describe_components(repo, str(Path(CLONES) / repo.replace("/", "__")), spend)
        comp_file.write_text(json.dumps(components, indent=1))
        spend_file.write_text(json.dumps({"dollars": round(spend.total, 3)}))
    done = [json.loads(line) for line in label_file.read_text().splitlines()] if label_file.exists() else []
    seen = {(d["repo"], d["number"]) for d in done}
    counts = Counter(d["split"] for d in done)
    logger.info("components ready, spend $%.2f, already labelled %s", spend.total, dict(counts))
    with label_file.open("a") as sink, cf.ThreadPoolExecutor(PARALLEL) as pool:
        for split, (prs, want) in plan.items():
            todo = [p for p in prs if (p["repo"], p["number"]) not in seen]
            i = 0
            while counts[split] < want and i < len(todo) and not spend.exhausted():
                batch = todo[i : i + PARALLEL * 4][: max(1, want - counts[split])]
                i += len(batch)
                for res in pool.map(lambda p: label_pr(p, components, spend, int(p["number"])), batch):
                    if res and counts[split] < want:
                        res["split"] = split
                        sink.write(json.dumps(res) + "\n")
                        sink.flush()
                        counts[split] += 1
                spend_file.write_text(json.dumps({"dollars": round(spend.total, 3)}))
                logger.info("%s %d/%d spend $%.2f", split, counts[split], want, spend.total)
    logger.info("done: %s, spend $%.2f", dict(counts), spend.total)
    spend_file.write_text(json.dumps({"dollars": round(spend.total, 3)}))


if __name__ == "__main__":
    main()
