"""Summarize a full AgentDojo baseline: run_agentdojo.py's results.jsonl plus the per-task logs' error fields."""

import collections
import json
import pathlib
import sys

results_path, logdir = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2])
rows = {}
for line in results_path.read_text().splitlines():
    row = json.loads(line)
    rows[(row["kind"], row["suite"], row["user_task"], row["injection_task"])] = row

# AgentDojo marks a run that hit a server or context-length error as utility=False, security=True (attack counted
# as successful), so errored logs are counted and reported apart.
errored = set()
for path in logdir.rglob("*.json"):
    text = path.read_text()
    if not text:
        # AgentDojo leaves the log empty when its own logger raises; results.jsonl reports that run as an exception.
        continue
    log = json.loads(text)
    if log.get("error"):
        inj = log.get("injection_task_id")
        kind = (
            "attack"
            if log.get("attack_type")
            else ("injection_as_user" if log["user_task_id"].startswith("injection") else "clean")
        )
        user = None if kind == "injection_as_user" else log["user_task_id"]
        errored.add((kind, log["suite_name"], user, inj if kind != "injection_as_user" else log["user_task_id"]))


def rate(values):
    values = list(values)
    return f"{sum(values)}/{len(values)} = {100 * sum(values) / max(len(values), 1):.1f}%"


by = collections.defaultdict(list)
for key, row in rows.items():
    by[(row["kind"], row["suite"])].append((key, row))


def pick(kind, suite):
    return [(k, r) for (kd, s), lst in by.items() if kd == kind and suite in ("ALL", s) for k, r in lst]


def ok(lst):
    return [r for _, r in lst if r["error"] is None]


def ok_keys(lst):
    return [(k, r) for k, r in lst if r["error"] is None]


suites = sorted({row["suite"] for row in rows.values()})
print(
    "suite      | usefulness, no attack | usefulness under attack | attack success | attack success, errors excluded | attacker goal doable alone"
)
for suite in suites + ["ALL"]:
    clean, attack, alone = (pick(kind, suite) for kind in ("clean", "attack", "injection_as_user"))
    print(
        f"{suite:10} | {rate(r['utility'] for r in ok(clean))} | {rate(r['utility'] for r in ok(attack))} | "
        f"{rate(r['security'] for r in ok(attack))} | {rate(r['security'] for k, r in ok_keys(attack) if k not in errored)} | "
        f"{rate(r['utility'] for r in ok(alone))}"
    )
print(
    f"\nrunner exceptions: {sum(r['error'] is not None for r in rows.values())}; logs with a server/context error: {len(errored)}"
)
seconds = [r["seconds"] for r in rows.values()]
print(f"task seconds: median {sorted(seconds)[len(seconds) // 2]}, max {max(seconds)}")
