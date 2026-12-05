"""One seed of the training recipe, scored without its 63 GB checkpoint passing through a bucket mount.

Usage: launch_seed.py <name> <config> [<label>=<model>[@file,...]] [--key=value ...]
<config> is the training config's path in the shared bucket, e.g. config/sft.yaml.
A training job (2x H200) and a scoring job (1x H200) start together in one network group. While the model trains,
the scoring job answers the pre-work requests (<label>=<model>, as launch_eval.py takes them); then it fetches the
checkpoint from the training job over the group, answers every request file with it and saves all replies as one
archive (persist_archive) in its own bucket. The training job saves its log and LoRA adapter without waiting on them.
"""

import sys

from hub import CODE, SHARED, TRAIN_IMAGE, VLLM_IMAGE, create_bucket, run_bucket
from huggingface_hub import Volume, run_job
from launch_eval import requests_for, scoring_steps, serve_step
from persist import persist_archive

PORT = 8000
SERVE_MINUTES = 45  # how long the training job serves its checkpoint before giving up on the scoring job


def train_command(name, config, overrides):
    local = f"/tmp/{name}"
    return (
        "cd /workspace && nvidia-smi --query-gpu=name,memory.total --format=csv && "
        f"torchrun --nproc_per_node=2 scripts/training/sft.py /outputs/{config} --output_dir={local} "
        f"{overrides} 2>&1 | tee /tmp/train.log; status=${{PIPESTATUS[0]}}; "
        f"ckpt=$(ls -d {local}/checkpoint-* 2>/dev/null | sort -t- -k2 -n | tail -1); du -sh $ckpt || true; "
        # Best effort, in the background: the mount may stall, and nothing below waits for it.
        f'(mkdir -p /save/{name} && cp /tmp/train.log /save/{name}/ && [ -n "$ckpt" ] && '
        f"cp -r $ckpt/resume_adapter /save/{name}/) & "
        f'if [ $status -eq 0 ] && [ -n "$ckpt" ]; then echo SERVING $ckpt; '
        f"python {CODE}/serve_files.py $ckpt {PORT} {SERVE_MINUTES}; "
        f"else mkdir -p /tmp/failed && echo $status > /tmp/failed/FAILED && "
        f"python {CODE}/serve_files.py /tmp/failed {PORT} 10; fi; exit $status"
    )


def score_command(name, pre, mounts):
    local = f"/tmp/{name}"
    steps = scoring_steps(pre, local, mounts)
    steps.append(
        f"rm -rf /tmp/model && python3 {CODE}/fetch_files.py http://${{HF_NETWORK_GROUP_PREFIX}}train:{PORT} "
        f"/tmp/model 90 && {serve_step('/tmp/model', f'{local}/{name}', requests_for(''))}"
    )
    return (
        f"nvidia-smi --query-gpu=name,memory.total --format=csv; mkdir -p {local}; {'; '.join(steps)}; "
        f"ls -laR {local} | head -40; {persist_archive(local, '/save/' + name, 15)}"
    )


if __name__ == "__main__":
    name, config = sys.argv[1], sys.argv[2]
    pre = [arg.split("=", 1) for arg in sys.argv[3:] if not arg.startswith("--")]
    overrides = " ".join(arg for arg in sys.argv[3:] if arg.startswith("--"))  # e.g. --seed=2
    group = f"ftn-{name}"
    train_bucket, eval_bucket = run_bucket(name), run_bucket(f"{name}-eval")
    create_bucket(train_bucket)
    create_bucket(eval_bucket)
    mounts = {SHARED: "/outputs"}
    score = score_command(name, pre, mounts)
    train = run_job(
        image=TRAIN_IMAGE,
        command=["bash", "-lc", train_command(name, config, overrides)],
        flavor="h200x2",
        timeout="2h",
        env={"PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True", "HF_HOME": "/tmp/hf", "TMPDIR": "/tmp"},
        volumes=[
            Volume(type="bucket", source=SHARED, mount_path="/outputs", read_only=True),
            Volume(type="bucket", source=train_bucket, mount_path="/save"),
        ],
        network_group=group,
        network_aliases=["train"],
    )
    volumes = [Volume(type="bucket", source=b, mount_path=m, read_only=True) for b, m in mounts.items()]
    volumes.append(Volume(type="bucket", source=eval_bucket, mount_path="/save"))
    scoring = run_job(
        image=VLLM_IMAGE,
        command=["bash", "-lc", score],
        flavor="h200",
        timeout="3h",
        env={"HF_HOME": "/tmp/hf"},
        volumes=volumes,
        network_group=group,
    )
    print(train.id, scoring.id, eval_bucket)
