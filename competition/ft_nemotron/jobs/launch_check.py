"""Judge checks on 1x H200: the one-command eval end to end on plain Lightning, then the general-skills set on plain
Lightning and on a trained checkpoint.

Usage: launch_check.py <name> <checkpoint path in the shared bucket>
Runs eval.sh from the copy of competition/ft_nemotron in the shared bucket (eval_inputs/ft_nemotron) and reads the
general-skills requests from eval_inputs/requests/general.jsonl. Saves the eval's replies and scores and both models'
general replies as one archive (persist_archive) in the job's own bucket.
"""

import sys

from hub import SHARED, VLLM_IMAGE, create_bucket, run_bucket
from huggingface_hub import Volume, run_job
from launch_eval import FREE_GPU, serve_step
from persist import persist_archive

BASE = "nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16"
REPO = "/outputs/eval_inputs/ft_nemotron"
GENERAL = "/outputs/eval_inputs/requests/general.jsonl"

if __name__ == "__main__":
    name, checkpoint = sys.argv[1], sys.argv[2]
    bucket = run_bucket(name)
    create_bucket(bucket)
    local, work = f"/tmp/{name}", "/tmp/evalwork"
    command = (
        f"nvidia-smi --query-gpu=name,memory.total --format=csv; mkdir -p {local}; "
        f"time bash {REPO}/eval.sh {BASE} {work} > {local}/eval_base.txt 2>&1 || echo FAILED eval.sh; "
        f"tail -40 {local}/eval_base.txt; cp -r {work}/scores {work}/replies {local}/ || true; {FREE_GPU}; "
        f"{serve_step(BASE, f'{local}/general_base', GENERAL)}; "
        f"rm -rf /tmp/model && time cp -r /outputs/{checkpoint} /tmp/model && "
        f"{serve_step('/tmp/model', f'{local}/general_trained', GENERAL)}; "
        f"ls -laR {local} | head -40; {persist_archive(local, '/save/' + name, 15)}"
    )
    job = run_job(
        image=VLLM_IMAGE,
        command=["bash", "-lc", command],
        flavor="h200",
        timeout="2h",
        env={"HF_HOME": "/tmp/hf"},
        volumes=[
            Volume(type="bucket", source=SHARED, mount_path="/outputs", read_only=True),
            Volume(type="bucket", source=bucket, mount_path="/save"),
        ],
    )
    print(job.id, bucket)
