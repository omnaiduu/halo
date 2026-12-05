"""Confirm that every file a job saved through its bucket mounts reached the bucket whole, then drop .verified so the
job may exit.

Usage: watch_save.py <job id> <bucket> <prefix or ""> [timeout minutes]
The job logs one line per file, "SAVING <path under prefix> <bytes> [sha256]", and then "SAVES LISTED". A file counts
once the bucket lists it under <prefix> at its full size; prints when each one lands and, at the end, which never did.
"""

import subprocess
import sys
import tempfile
import time

from hub import HF_CLI
from huggingface_hub import HfApi

job_id, bucket, prefix = sys.argv[1:4]
deadline = time.time() + 60 * (int(sys.argv[4]) if len(sys.argv) > 4 else 30)
api = HfApi()


def under_prefix(path):
    return "/".join(part for part in (prefix, path) if part)


def bucket_sizes():
    listing = subprocess.run(
        [HF_CLI, "buckets", "list", "/".join(part for part in (bucket, prefix) if part), "-R"],
        capture_output=True,
        text=True,
    ).stdout
    sizes = {}
    for line in listing.splitlines():
        parts = line.split()
        if len(parts) >= 4 and parts[0].isdigit():
            sizes[parts[-1]] = int(parts[0])
    return sizes


started = time.time()
expected, landed = {}, {}
while time.time() < deadline:
    lines = list(api.fetch_job_logs(job_id=job_id))
    expected = {under_prefix(p[1]): int(p[2]) for p in (line.split() for line in lines) if p[:1] == ["SAVING"]}
    sizes = bucket_sizes()
    for path, size in expected.items():
        if path not in landed and sizes.get(path) == size:
            landed[path] = time.time() - started
            print(
                f"{time.strftime('%H:%M:%S')} landed {path} ({size / 1e9:.2f} GB) after {landed[path]:.0f} s",
                flush=True,
            )
    if expected and len(landed) == len(expected) and any(line.startswith("SAVES LISTED") for line in lines):
        with tempfile.NamedTemporaryFile("w", suffix=".txt") as f:
            f.write("ok\n")
            f.flush()
            target = f"hf://buckets/{bucket}/{under_prefix('.verified')}"
            subprocess.run([HF_CLI, "buckets", "cp", f.name, target], check=True, capture_output=True)
        print(f"VERIFIED {len(landed)} files, {sum(expected.values()) / 1e9:.1f} GB", flush=True)
        sys.exit(0)
    if api.inspect_job(job_id=job_id).status.stage in ("COMPLETED", "ERROR", "CANCELED", "DELETED"):
        break
    time.sleep(30)
missing = sorted(set(expected) - set(landed))
sys.exit(f"NOT SAVED: {len(missing)} of {len(expected)} files never landed whole: {' '.join(missing)}")
