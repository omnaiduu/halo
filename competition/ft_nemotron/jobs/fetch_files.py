"""Fetch every file a serve_files.py server lists, check each size, then tell the server to stop.
Usage: fetch_files.py <base url> <dest dir> <max wait minutes>
Exits non-zero when the server never answers, lists FAILED (the training job failed), or a file arrives at the wrong
size; the server is told to stop in every case once it has answered."""

import concurrent.futures
import contextlib
import os
import shutil
import sys
import time
import urllib.parse
import urllib.request

base, dest, wait = sys.argv[1].rstrip("/"), sys.argv[2], int(sys.argv[3])


def get(path):
    return urllib.request.urlopen(f"{base}/{urllib.parse.quote(path)}", timeout=120)


def fetch(rel, size):
    path = os.path.join(dest, rel)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    for attempt in range(3):
        try:
            with get(rel) as r, open(path, "wb") as f:
                shutil.copyfileobj(r, f, 16 << 20)
        except OSError as e:
            print(f"{rel}: attempt {attempt + 1} failed: {e}", flush=True)
            continue
        if os.path.getsize(path) == size:
            return
        print(f"{rel}: attempt {attempt + 1} got {os.path.getsize(path)} of {size} bytes", flush=True)
    raise RuntimeError(f"{rel} did not arrive at {size} bytes")


deadline = time.time() + wait * 60
while True:
    try:
        with get("manifest.txt") as r:
            manifest = r.read().decode()
        break
    except OSError:
        if time.time() > deadline:
            sys.exit(f"no server at {base} after {wait} min")
        time.sleep(15)
want = {rel: int(size) for rel, size in (line.rsplit(" ", 1) for line in manifest.splitlines() if line.strip())}
try:
    if "FAILED" in want:
        sys.exit("the server lists FAILED: the training job failed")
    start = time.time()
    with concurrent.futures.ThreadPoolExecutor(8) as pool:
        for future in [pool.submit(fetch, rel, size) for rel, size in want.items()]:
            future.result()
    seconds = time.time() - start
    print(
        f"fetched {len(want)} files, {sum(want.values()) / 1e9:.1f} GB in {seconds:.0f} s "
        f"({sum(want.values()) / 1e6 / max(seconds, 1):.0f} MB/s)",
        flush=True,
    )
finally:
    with contextlib.suppress(OSError):
        get("__finish").read()
