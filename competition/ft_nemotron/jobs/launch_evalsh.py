"""Run eval.sh, the judges' scoring command, on one model in a 1x H200 job, as the judges will: the model straight
from the Hub, the code from the shared bucket.

Usage: launch_evalsh.py <name> <model hub id>
The replies and scores land as one archive (persist_archive) in the job's bucket, under <name>/; fetch it with
watch_archive.py <job id> <bucket> <name> <dest dir>.
"""

import sys

from hub import SHARED, VLLM_IMAGE, create_bucket, run_bucket, sync_code
from huggingface_hub import Volume, run_job
from launch_seed import eval_step
from persist import persist_archive

if __name__ == "__main__":
    name, model = sys.argv[1:3]
    bucket = run_bucket(name)
    create_bucket(bucket)
    sync_code()
    local = f"/tmp/{name}"
    command = (
        f"nvidia-smi --query-gpu=name,memory.total --format=csv; {eval_step(model, local)}; "
        f"{persist_archive(local, '/save/' + name, 15)}"
    )
    job = run_job(
        image=VLLM_IMAGE,
        command=["bash", "-lc", command],
        flavor="h200",
        timeout="1h",
        env={"HF_HOME": "/tmp/hf"},
        volumes=[
            Volume(type="bucket", source=SHARED, mount_path="/outputs", read_only=True),
            Volume(type="bucket", source=bucket, mount_path="/save"),
        ],
    )
    print(job.id, bucket)
