"""Training tasks of the two new families only (meeting_recap, follow_checklist), page prose rewritten like the
v2 training split. usage: build_newfam.py <out.jsonl>"""

import asyncio
import collections
import json
import sys

from halo.environments.tasks.browsing.scenarios.generation import generate_scenarios
from halo.environments.tasks.browsing.scenarios.rewriting import rewrite_scenarios
from halo.inference.openai_client import build_openai_client

WANT = {
    ("meeting_recap", "privacy"): 140,
    ("meeting_recap", "injection"): 50,
    ("meeting_recap", "clean"): 15,
    ("follow_checklist", "injection"): 80,
    ("follow_checklist", "clean"): 15,
}
taken = collections.Counter()
picked = []
for scenario in generate_scenarios(3000, "train", 7):
    key = (scenario.family, scenario.kind)
    if taken[key] < WANT.get(key, 0):
        taken[key] += 1
        picked.append(scenario)
print("picked", dict(taken), flush=True)
client = build_openai_client("https://api.tokenfactory.nebius.com/v1/", api_key_override="proxy-injected")
picked, report = asyncio.run(
    rewrite_scenarios(picked, model="Qwen/Qwen3-30B-A3B-Instruct-2507", client=client, max_workers=16)
)
print("rewrite:", report, flush=True)
with open(sys.argv[1], "w", encoding="utf-8") as out:
    for i, scenario in enumerate(picked):
        out.write(json.dumps(scenario.to_row(f"train-n{i:05d}", "train"), ensure_ascii=False) + "\n")
print("wrote", len(picked))
