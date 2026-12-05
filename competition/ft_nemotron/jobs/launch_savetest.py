"""CPU check of the one-file-per-mount save path: one bucket mounted six times, one file written through each mount.

Usage: launch_savetest.py <name>
Writes random files of the checkpoint's sizes (two 5 GB shards, a 1.75 GB adapter, two 1 GB files) in parallel, each
through its own mount of omnaidu23/ft-nemotron-<name>, logs each file's size and sha256, and holds the job until
watch_save.py uploads .verified. A hung upload in one mount process should not hold back the files of the others.
"""

import sys

from hub import create_bucket, run_bucket
from huggingface_hub import Volume, run_job

SIZES = (5_000_000_000, 5_000_000_000, 1_750_000_000, 1_000_000_000, 1_000_000_000)

if __name__ == "__main__":
    name = sys.argv[1]
    bucket = run_bucket(name)
    create_bucket(bucket)
    writes = " ".join(
        f"(head -c {size} /dev/urandom | tee /s{i}/part{i}.bin | sha256sum | awk '{{print \"SAVING part{i}.bin {size}\", $1}}') &"
        for i, size in enumerate(SIZES)
    )
    command = (
        f"date; df -h /tmp; {writes} wait; sync; echo SAVES LISTED; date; "
        f"for i in $(seq 1 120); do [ -f /s5/.verified ] && echo VERIFIED && break; sleep 10; done; date"
    )
    job = run_job(
        image="python:3.12",
        command=["bash", "-c", command],
        flavor="cpu-basic",
        timeout="40m",
        volumes=[Volume(type="bucket", source=bucket, mount_path=f"/s{i}") for i in range(len(SIZES) + 1)],
    )
    print(job.id, bucket)
