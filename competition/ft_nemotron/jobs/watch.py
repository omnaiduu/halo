"""Poll a bucket until <prefix>/manifest.txt exists and every file it lists is there at its size; then drop the
.verified marker so the job may exit. Exits 2 when nothing new arrives for <stall> minutes after the first file.
Usage: watch.py <bucket> <prefix> [timeout minutes] [stall minutes]"""

import subprocess
import sys
import tempfile
import time

from hub import HF_CLI

bucket, prefix = sys.argv[1], sys.argv[2]
deadline = time.time() + 60 * (int(sys.argv[3]) if len(sys.argv) > 3 else 120)
stall_after = 60 * (int(sys.argv[4]) if len(sys.argv) > 4 else 12)


def listing():
    out = subprocess.run(
        [HF_CLI, "buckets", "list", f"{bucket}/{prefix}", "-R"], capture_output=True, text=True
    ).stdout
    sizes = {}
    for line in out.splitlines():
        parts = line.split()
        if len(parts) >= 4 and parts[0].isdigit():
            sizes[parts[-1].removeprefix(f"{prefix}/")] = int(parts[0])
    return sizes


last_change, previous = None, None
while time.time() < deadline:
    have = listing()
    if have != previous:
        last_change, previous = time.time(), have
    if "manifest.txt" in have:
        with tempfile.TemporaryDirectory() as d:
            subprocess.run(
                [HF_CLI, "buckets", "cp", f"hf://buckets/{bucket}/{prefix}/manifest.txt", f"{d}/m"],
                check=True,
                capture_output=True,
            )
            with open(f"{d}/m") as f:
                want = dict(line.rsplit(" ", 1) for line in f.read().splitlines() if line.strip())
        missing = [f for f, s in want.items() if have.get(f) != int(s)]
        print(
            f"{time.strftime('%H:%M:%S')} {len(want) - len(missing)}/{len(want)} files, "
            f"{sum(int(s) for s in want.values()) / 1e9:.1f} GB expected; missing {missing[:3]}",
            flush=True,
        )
        if not missing:
            with tempfile.NamedTemporaryFile("w", suffix=".txt") as f:
                f.write("ok\n")
                f.flush()
                subprocess.run(
                    [HF_CLI, "buckets", "cp", f.name, f"hf://buckets/{bucket}/{prefix}/.verified"], check=True
                )
            print("VERIFIED", flush=True)
            sys.exit(0)
    else:
        print(f"{time.strftime('%H:%M:%S')} waiting for manifest ({len(have)} files so far)", flush=True)
    if have and time.time() - last_change > stall_after:
        print(f"STALLED: nothing new for {stall_after // 60} min", flush=True)
        sys.exit(2)
    time.sleep(30)
sys.exit("timed out")
