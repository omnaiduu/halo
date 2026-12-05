"""CPU check of the checkpoint save path (push_and_wait): random files uploaded by xet_push.py.

Usage: launch_savetest.py <name>
Writes files of an adapter-only save's sizes (the 1.75 GB adapter, the tokenizer, a small file), then uploads them with
the write tokens xet_save.py leaves in omnaidu23/ft-nemotron-<name>, which the job mounts read-only. Watch it with:
xet_save.py <job id> <bucket> model 40
"""

import sys

from hub import CODE, SHARED, create_bucket, run_bucket, sync_code
from huggingface_hub import Volume, run_job
from persist import push_and_wait

SIZES = (1_750_000_000, 17_000_000, 100_000)

if __name__ == "__main__":
    name = sys.argv[1]
    bucket = run_bucket(name)
    create_bucket(bucket)
    sync_code()
    writes = " && ".join(f"head -c {size} /dev/urandom > /tmp/ckpt/part{i}.bin" for i, size in enumerate(SIZES))
    command = (
        f"pip install -q hf-xet==1.7.0 && mkdir -p /tmp/ckpt && {writes} && date && ls {CODE}/jobs && "
        f"{push_and_wait('/tmp/ckpt', '/xet', 'model', 20)}; date"
    )
    job = run_job(
        image="python:3.12",
        command=["bash", "-c", command],
        flavor="cpu-basic",
        timeout="45m",
        volumes=[
            Volume(type="bucket", source=SHARED, mount_path="/outputs", read_only=True),
            Volume(type="bucket", source=bucket, mount_path="/xet", read_only=True),
        ],
    )
    print(job.id, bucket)
