"""Print one line per new event across jobs: a stage change, a milestone or failure line in a job's log, or a
watcher's final line. Usage: monitor_jobs.py <jobs file: name id per line> <watcher log>... ; runs until stopped."""

import re
import sys
import time

from huggingface_hub import HfApi

EVENT = re.compile(
    r"SERVING.*|fetched \d+ files.*|no server.*|lists FAILED.*|FAILED /tmp.*|PACKED.*|^VERIFIED$|B64BEGIN|"
    r"Traceback.*|\w*Error: .*|OutOfMemory.*|NCCL error.*|'train_runtime': [0-9.]+|^real\s.*|Killed.*|"
    r"did not arrive.*|attempt \d failed.*"
)
DONE = re.compile(r"VERIFIED|RECOVERED|timed out|ended|never")
api = HfApi()
with open(sys.argv[1]) as f:
    jobs = [line.split() for line in f if line.strip()]
watchers = sys.argv[2:]
stage, seen, final = {}, {}, {}
while True:
    for name, job_id in jobs:
        try:
            s = api.inspect_job(job_id=job_id).status.stage
            lines = list(api.fetch_job_logs(job_id=job_id))
        except Exception as e:  # a transient API error must not end the watch
            print(f"{name}: API error {type(e).__name__}", flush=True)
            continue
        if stage.get(name) != s:
            stage[name] = s
            print(f"{name}: {s}", flush=True)
        events = []
        for line in lines:
            m = EVENT.search(line.strip())
            if m and len(line) < 400:
                events.append(m.group(0)[:200])
        for event in events[len(seen.get(name, [])) :]:
            print(f"{name}: {event}", flush=True)
        seen[name] = events
    for path in watchers:
        try:
            with open(path) as f:
                text = f.read().splitlines()
        except OSError:
            continue
        done = [line for line in text if DONE.search(line)]
        if done and final.get(path) != done:
            final[path] = done
            print(f"WATCHER {path.rsplit('/', 1)[-1]}: {' | '.join(done)}", flush=True)
    time.sleep(60)
