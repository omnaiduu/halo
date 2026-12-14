"""Risk ranking scores every model must beat, read from the eval rows alone: no model, no GPU.

lines: more changed lines is riskier.  files: more changed files is riskier.  fix_title: the title says fix or bug.
For each risk task it prints AUC with a 95% bootstrap interval and the share of risky PRs caught when the riskiest 10%
and 20% of PRs go to a human.

Usage: python3 gate_baselines.py <eval_rows.json>
"""

import json
import math
import random
import re
import sys
from pathlib import Path

RISK_TASKS = ("risk", "risk_level")
BOOTSTRAP = 1000
CAUGHT_AT = (0.1, 0.2)
RULES = {
    "lines": lambda r: r["lines"],
    "files": lambda r: r["files"],
    "fix_title": lambda r: float(bool(re.search(r"\b(fix|fixes|fixed|bug|bugfix|hotfix)\b", r["title"], re.I))),
}


def auc(pairs: list[tuple[float, bool]]) -> float:
    """Mann-Whitney AUC by ranks, ties counted half."""
    ranked = sorted(pairs, key=lambda p: p[0])
    rank_sum, pos, i = 0.0, 0, 0
    while i < len(ranked):
        j = i
        while j < len(ranked) and ranked[j][0] == ranked[i][0]:
            j += 1
        tied_pos = sum(t for _, t in ranked[i:j])
        rank_sum += tied_pos * (i + j + 1) / 2
        pos += tied_pos
        i = j
    neg = len(ranked) - pos
    return (rank_sum - pos * (pos + 1) / 2) / (pos * neg) if pos and neg else float("nan")


def caught(pairs: list[tuple[float, bool]], share: float) -> float:
    """Share of risky rows in the top `share` by score; a tie at the cut counts its risky rows pro rata."""
    total = sum(t for _, t in pairs)
    budget = math.ceil(share * len(pairs))
    ranked = sorted(pairs, key=lambda p: -p[0])
    got, i = 0.0, 0
    while budget > 0 and i < len(ranked):
        j = i
        while j < len(ranked) and ranked[j][0] == ranked[i][0]:
            j += 1
        group = ranked[i:j]
        take = min(budget, len(group))
        got += sum(t for _, t in group) * take / len(group)
        budget -= take
        i = j
    return got / total if total else float("nan")


def interval(pairs: list[tuple[float, bool]], stat, rng: random.Random) -> tuple[float, float]:
    draws = sorted(stat([pairs[rng.randrange(len(pairs))] for _ in pairs]) for _ in range(BOOTSTRAP))
    return draws[int(0.025 * BOOTSTRAP)], draws[int(0.975 * BOOTSTRAP) - 1]


def is_risky(row: dict) -> bool:
    return row["letters"].index(row["truth"]) > 0


def report(name: str, pairs: list[tuple[float, bool]], rng: random.Random) -> str:
    lo, hi = interval(pairs, auc, rng)
    shares = "  ".join(f"top {int(s * 100)}%: {caught(pairs, s):.2f}" for s in CAUGHT_AT)
    return f"  {name:12s} AUC {auc(pairs):.3f} [{lo:.3f},{hi:.3f}]   caught {shares}"


def main() -> None:
    rows = json.loads(Path(sys.argv[1]).read_text())
    rng = random.Random(0)
    for task in RISK_TASKS:
        sub = [r for r in rows if r["task"] == task]
        print(f"{task}: {len(sub)} rows, {sum(map(is_risky, sub))} risky, {len({r['repo'] for r in sub})} repos")
        for name, rule in RULES.items():
            print(report(name, [(rule(r), is_risky(r)) for r in sub], rng))


if __name__ == "__main__":
    main()
