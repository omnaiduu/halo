"""Run eval.sh, the judges' scoring command, on each model in turn in one 1x H200 job, as the judges will: the model
straight from the Hub, the code from the shared bucket.

Usage: launch_evalsh.py <name> <model hub id>...
Model i's replies and scores go to eval<i>/; all of them land as one archive (persist_archive) in the job's bucket,
under <name>/. Fetch it with watch_archive.py <job id> <bucket> <name> <dest dir>.
"""

import sys

from hub import SHARED, VLLM_IMAGE, create_bucket, run_bucket, sync_code
from huggingface_hub import Volume, run_job
from launch_seed import eval_step
from persist import persist_archive

if __name__ == "__main__":
    name, models = sys.argv[1], sys.argv[2:]
    bucket = run_bucket(name)
    create_bucket(bucket)
    sync_code()
    local = f"/tmp/{name}"
    steps = [eval_step(model, f"{local}/eval{i}") for i, model in enumerate(models)]
    command = "; ".join(
        ["nvidia-smi --query-gpu=name,memory.total --format=csv", *steps, persist_archive(local, "/save/" + name, 15)]
    )
    job = run_job(
        image=VLLM_IMAGE,
        command=["bash", "-lc", command],
        flavor="h200",
        timeout=f"{len(models)}h",
        env={"HF_HOME": "/tmp/hf"},
        volumes=[
            Volume(type="bucket", source=SHARED, mount_path="/outputs", read_only=True),
            Volume(type="bucket", source=bucket, mount_path="/save"),
        ],
    )
    print(job.id, bucket)
