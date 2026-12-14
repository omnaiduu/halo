"""What risky and safe mean for the PR gate, and which repos are held out. Training and eval rows both read these.

Risky: a later commit reverted the PR or named it as the cause of a fix (gate_outcomes.py writes them as "bad").
Safe: no later commit names the PR at all, and the PR is not itself a revert.
"""

import datetime as dt
import random
import re

HELD_OUT_REPOS = (
    "vllm-project/vllm",
    "huggingface/transformers",
    "sgl-project/sglang",
    "vercel/next.js",
    "ray-project/ray",
    "denoland/deno",
    "vitejs/vite",
)
SAFE_PER_RISKY = 2
SAME_FORTNIGHT_DAYS = 14


def risk_title(subject: str) -> str:
    """The title a gate sees at merge time: the author's tags ([Bugfix], fix(x):) kept, only the "(#N)" dropped."""
    return re.sub(r"\s*\(#\d+\)\s*$", "", subject).strip()


def safe_numbers(data: dict) -> list[str]:
    return [str(n) for n in data["good"] if not data["meta"][str(n)]["subject"].lower().startswith("revert")]


def pair_safe(
    data: dict, risky: list[str], rng: random.Random, exclude: set[str] = frozenset()
) -> dict[str, list[str]]:
    """For each risky PR, safe PRs of the same repo merged within SAME_FORTNIGHT_DAYS, none used twice.

    Twice SAFE_PER_RISKY are returned as spares, since some diffs can't be read; the caller keeps SAFE_PER_RISKY.
    """
    by_date = sorted((data["meta"][n]["date"], n) for n in safe_numbers(data) if n not in exclude)
    picks, used = {}, set()
    for n in risky:
        day = dt.date.fromisoformat(data["meta"][n]["date"])
        near = [
            p
            for d, p in by_date
            if abs((dt.date.fromisoformat(d) - day).days) <= SAME_FORTNIGHT_DAYS and p not in used
        ]
        picks[n] = rng.sample(near, min(SAFE_PER_RISKY * 2, len(near)))
        used.update(picks[n])
    return picks
