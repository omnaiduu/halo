"""One LoRA SFT run on HF Jobs (2x H200), saved through the job's bucket mount.

Usage: launch_train.py <name> [--key=value ...]
Reads the config and data from the shared bucket, mounted read-only, and writes the run to its own bucket. Use
launch_seed.py while bucket uploads from jobs stall: it never sends the checkpoint through the mount.
"""

import sys

from hub import SHARED, TRAIN_IMAGE, create_bucket, run_bucket
from huggingface_hub import Volume, run_job
from persist import persist

if __name__ == "__main__":
    name = sys.argv[1]
    overrides = " ".join(sys.argv[2:])  # e.g. --seed=2
    bucket = run_bucket(name)
    create_bucket(bucket)
    local = f"/tmp/{name}"
    command = (
        "cd /workspace && nvidia-smi --query-gpu=name,memory.total --format=csv && df -h /tmp && "
        f"torchrun --nproc_per_node=2 scripts/training/sft.py /outputs/config/sft.yaml --output_dir={local} "
        f"{overrides} 2>&1 | tee /tmp/train.log; status=${{PIPESTATUS[0]}}; mkdir -p {local}; "
        f"cp /tmp/train.log {local}/train.log; du -sh {local}/* || true; {persist(local, '/save/' + name)}; exit $status"
    )
    job = run_job(
        image=TRAIN_IMAGE,
        command=["bash", "-lc", command],
        flavor="h200x2",
        timeout="2h",
        env={"PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True", "HF_HOME": "/tmp/hf", "TMPDIR": "/tmp"},
        volumes=[
            Volume(type="bucket", source=SHARED, mount_path="/outputs", read_only=True),
            Volume(type="bucket", source=bucket, mount_path="/save"),
        ],
    )
    print(job.id, bucket)
