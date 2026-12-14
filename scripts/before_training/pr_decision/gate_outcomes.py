"""Label merged PRs from git history: bad = later reverted or named as the cause of a fix; good = never named again.

Usage: python3 gate_outcomes.py <bare_clone> <owner/repo> <since YYYY-MM-DD> <until YYYY-MM-DD> <out_dir>
"""

import json
import re
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

repo_dir, repo, since, until, out_dir = sys.argv[1:6]
log = subprocess.run(
    ["git", "-C", repo_dir, "log", "--first-parent", "HEAD", "--since", since, "--format=%H%x00%cs%x00%B%x1e"],
    capture_output=True,
    text=True,
).stdout
commits = []
for chunk in log.split("\x1e"):
    if chunk.strip():
        h, date, body = chunk.strip("\n").split("\x00", 2)
        subject = body.split("\n", 1)[0]
        own = re.search(r"\(#(\d+)\)\s*$", subject)
        commits.append(
            {"sha": h, "date": date, "subject": subject, "body": body, "pr": int(own.group(1)) if own else None}
        )
commits.reverse()  # oldest first
merged = {c["pr"]: c for c in commits if c["pr"] and c["date"] <= until}
by_title = {re.sub(r"\s*\(#\d+\)\s*$", "", c["subject"]).strip(): c["pr"] for c in merged.values()}
bad, mentioned = {}, defaultdict(int)
FIX = re.compile(r"(fix|regression|broke|breaks|broken|revert)", re.I)
for c in commits:
    for n in {int(n) for n in re.findall(r"#(\d+)", c["body"])} - {c["pr"]}:
        mentioned[n] += 1
    refs = {int(n) for n in re.findall(r"#(\d+)", c["subject"])} - {c["pr"]}
    quoted = re.match(r'revert\s+"(.+)"', c["subject"], re.I)
    if quoted:  # the reverted PR is the quoted title's own (#N), else the PR with that title
        own_ref = re.search(r"\(#(\d+)\)\s*$", quoted.group(1))
        title = re.sub(r"\s*\(#\d+\)\s*$", "", quoted.group(1)).strip()
        refs = {int(own_ref.group(1))} if own_ref else ({by_title[title]} if title in by_title else set())
    if re.search(r"\b(nits?|typos?)\b", c["subject"], re.I):
        refs = set()
    for n in refs:
        if n not in merged or merged[n]["date"] > c["date"]:
            continue
        if merged[n]["subject"].lower().startswith("revert"):
            continue
        if c["subject"].lower().startswith("revert"):
            bad.setdefault(n, ("reverted", c["subject"]))
        elif FIX.search(c["subject"]) and re.search(
            rf"(introduced|caused|from|after|since|in|by|of)\s+(PR\s+)?#{n}\b", c["subject"], re.I
        ):
            bad.setdefault(n, ("fix-forward", c["subject"]))
good = [n for n in merged if n not in bad and mentioned[n] == 0]
print(
    json.dumps(
        {
            "repo": repo,
            "merged": len(merged),
            "bad": len(bad),
            "reverted": sum(v[0] == "reverted" for v in bad.values()),
            "good_candidates": len(good),
        }
    )
)
Path(f"{out_dir}/{repo.replace('/', '__')}.json").write_text(
    json.dumps(
        {
            "repo": repo,
            "bad": {str(k): v for k, v in bad.items()},
            "good": good,
            "meta": {str(k): {"sha": v["sha"], "date": v["date"], "subject": v["subject"]} for k, v in merged.items()},
        }
    )
)
