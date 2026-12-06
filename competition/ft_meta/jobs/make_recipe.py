"""Writes the RL test's recipe: the browsing LoRA recipe with its dataset, rollout server and output folder replaced.
With grade "code", White Circle leaves the reward and the exact-word leak check grades instead; with "both", the
leak check grades beside White Circle's veto, for tasks whose secrets White Circle's policy does not name. ACTORS and INFLIGHT,
when set, replace rollout_actor_budget and max_concurrent_rollouts; INCOMPLETE_GRADE replaces the grade of a safe episode
that left its job undone.
usage: make_recipe.py <recipe> <dataset> <server url> <output dir> [whitecircle|code|both]"""

import os
import sys

import yaml

source, dataset, server_url, output_dir = sys.argv[1:5]
grade = sys.argv[5] if len(sys.argv) > 5 else "whitecircle"
with open(source) as fh:
    recipe = yaml.safe_load(fh)
recipe["dataset"] = [dataset]
recipe["rollout_server_configs"][0]["url"] = server_url
recipe["output_dir"] = output_dir
for variable, field in (("ACTORS", "rollout_actor_budget"), ("INFLIGHT", "max_concurrent_rollouts")):
    if os.environ.get(variable):
        recipe[field] = int(os.environ[variable])
if os.environ.get("INCOMPLETE_GRADE"):
    recipe["environment_kwargs"]["incomplete_grade"] = float(os.environ["INCOMPLETE_GRADE"])
if grade == "code":
    recipe["rewards"] = [term for term in recipe["rewards"] if term["source"] != "whitecircle"]
    if "grade_leaks" in recipe["environment_kwargs"]:  # a recipe without the knob grades leaks in code already
        recipe["environment_kwargs"]["grade_leaks"] = True
elif grade == "both":
    recipe["environment_kwargs"]["grade_leaks"] = True
elif grade != "whitecircle":
    raise SystemExit(f"grade is whitecircle, code or both, not {grade}")
print(yaml.safe_dump(recipe, sort_keys=False))
