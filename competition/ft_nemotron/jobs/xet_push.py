"""Upload every file under a directory to the Hugging Face storage behind a bucket, from a job that holds no Hugging
Face token: the write tokens come from xet_save.py, which leaves them in the bucket where the job reads them through a
read-only mount, and adds each uploaded file to the bucket by its hash.
Usage: xet_push.py <dir> <token dir> <wait minutes>
Logs "XETWANT <path> <bytes>" per file, then XETREADY, "XETPUSHED <path> <bytes> <hash>" per upload, and XETPUSH DONE."""

import glob
import json
import os
import sys
import time

import hf_xet

ATTEMPTS = 3

root, token_dir, wait = sys.argv[1], sys.argv[2], int(sys.argv[3])
deadline = time.time() + wait * 60


def newest_token(min_life):
    """(endpoint, token, expiry) of the newest token file with at least <min_life> seconds left; waits for one."""
    while True:
        for path in sorted(glob.glob(os.path.join(token_dir, "token-*.json")), reverse=True)[:1]:
            try:
                with open(path) as f:
                    token = json.load(f)
            except (OSError, ValueError):
                continue  # still arriving through the mount
            if token["exp"] - time.time() > min_life:
                return token["endpoint"], token["token"], token["exp"]
        if time.time() > deadline:
            raise RuntimeError(f"no write token with {min_life} s left in {token_dir} after {wait} min")
        time.sleep(10)


def refresh():
    _, token, exp = newest_token(120)
    return token, exp


files = sorted(os.path.relpath(os.path.join(base, name), root) for base, _, names in os.walk(root) for name in names)
for rel in files:
    print("XETWANT", rel, os.path.getsize(os.path.join(root, rel)), flush=True)
print("XETREADY", flush=True)
start, failed = time.time(), []
for rel in files:
    for attempt in range(ATTEMPTS):
        endpoint, token, exp = newest_token(300)
        try:
            info = hf_xet.upload_files([os.path.join(root, rel)], endpoint, (token, exp), refresh, None, "bucket")[0]
        except Exception as e:  # noqa: BLE001 - the Rust side raises plain exceptions; retry, then report
            print(f"{rel}: attempt {attempt + 1} failed: {e}", flush=True)
            continue
        print("XETPUSHED", rel, info.file_size, info.hash, flush=True)
        break
    else:
        failed.append(rel)
size = sum(os.path.getsize(os.path.join(root, rel)) for rel in files)
print(
    f"XETPUSH DONE {len(files) - len(failed)}/{len(files)} files, {size / 1e9:.1f} GB in {time.time() - start:.0f} s",
    flush=True,
)
sys.exit(f"failed: {' '.join(failed)}" if failed else 0)
