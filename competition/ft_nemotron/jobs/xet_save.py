"""Save what a job's xet_push.py uploads: feed it write tokens through its bucket and add each uploaded file to the bucket.
Usage: xet_save.py <job id> <bucket> <prefix> [timeout minutes]
Once the job logs XETREADY, a fresh 15-minute write token lands at xet-tokens/token-<time>.json every 4 minutes; each
"XETPUSHED <path> <bytes> <hash>" becomes <prefix>/<path>. When every XETWANT file is listed at its size, it drops
<prefix>/.verified, deletes the tokens and exits 0; otherwise it exits naming the files that never landed."""

import json
import sys
import time

from huggingface_hub import HfApi, constants
from huggingface_hub.utils import build_hf_headers, disable_progress_bars, get_session, hf_raise_for_status

job_id, bucket, prefix = sys.argv[1:4]
deadline = time.time() + 60 * (int(sys.argv[4]) if len(sys.argv) > 4 else 120)
TOKEN_EVERY = 240  # seconds; each token lives 15 minutes
api = HfApi()
disable_progress_bars()


def mint_token():
    response = get_session().get(f"{api.endpoint}/api/buckets/{bucket}/xet-write-token", headers=build_hf_headers())
    hf_raise_for_status(response)
    h = response.headers
    return {
        "endpoint": h[constants.HUGGINGFACE_HEADER_X_XET_ENDPOINT],
        "token": h[constants.HUGGINGFACE_HEADER_X_XET_ACCESS_TOKEN],
        "exp": int(h[constants.HUGGINGFACE_HEADER_X_XET_EXPIRATION]),
    }


def add_by_hash(entries):
    """Add (path, hash) entries to the bucket; the data is already in its storage."""
    now = int(time.time() * 1000)
    body = "".join(json.dumps({"type": "addFile", "path": p, "xetHash": h, "mtime": now}) + "\n" for p, h in entries)
    headers = {"Content-Type": "application/x-ndjson", **build_hf_headers()}
    response = get_session().post(f"{api.endpoint}/api/buckets/{bucket}/batch", headers=headers, content=body.encode())
    hf_raise_for_status(response)
    failed = response.json().get("failed", [])
    if failed:
        print(f"add failed: {failed}", flush=True)


def listed_sizes():
    return {f.path: f.size for f in api.list_bucket_tree(bucket, prefix=prefix, recursive=True) if f.type == "file"}


def tokens():
    return sorted(
        f.path for f in api.list_bucket_tree(bucket, prefix="xet-tokens", recursive=True) if f.type == "file"
    )


def drop_tokens(keep=0):
    held = tokens()
    if len(held) > keep:
        api.batch_bucket_files(bucket, delete=held[: len(held) - keep])


last_token, added, want = 0.0, set(), {}
try:
    while time.time() < deadline:
        lines = [line.strip() for line in api.fetch_job_logs(job_id=job_id)]
        want = {f"{prefix}/{p[1]}": int(p[2]) for p in (line.split() for line in lines) if p[:1] == ["XETWANT"]}
        pushed = {f"{prefix}/{p[1]}": p[3] for p in (line.split() for line in lines) if p[:1] == ["XETPUSHED"]}
        if "XETREADY" in lines and time.time() - last_token > TOKEN_EVERY:
            stamp = int(time.time())
            api.batch_bucket_files(bucket, add=[(json.dumps(mint_token()).encode(), f"xet-tokens/token-{stamp}.json")])
            drop_tokens(keep=2)
            last_token = time.time()
            print(f"{time.strftime('%H:%M:%S')} token-{stamp} left for the job", flush=True)
        new = [(p, h) for p, h in pushed.items() if p not in added]
        if new:
            add_by_hash(new)
            added.update(p for p, _ in new)
        sizes = listed_sizes() if want else {}
        landed = [p for p, size in want.items() if sizes.get(p) == size]
        if new:
            print(f"{time.strftime('%H:%M:%S')} {len(landed)}/{len(want)} files listed at size", flush=True)
        if want and len(landed) == len(want) and any(line.startswith("XETPUSH DONE") for line in lines):
            api.batch_bucket_files(bucket, add=[(b"ok\n", f"{prefix}/.verified")])
            print(f"VERIFIED {len(want)} files, {sum(want.values()) / 1e9:.1f} GB under {bucket}/{prefix}", flush=True)
            sys.exit(0)
        if api.inspect_job(job_id=job_id).status.stage in ("COMPLETED", "ERROR", "CANCELED", "DELETED") and not new:
            break
        time.sleep(30)
finally:
    drop_tokens()
sizes = listed_sizes()
missing = sorted(p for p, size in want.items() if sizes.get(p) != size)
sys.exit(f"NOT SAVED: {len(missing)} files never listed at size: {' '.join(missing)}")
