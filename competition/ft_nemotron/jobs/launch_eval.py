"""One scoring job on 1x H200: serve each model in turn with vLLM and answer request files.

Usage: launch_eval.py <name> <label>=<model>[@file,...] ...
<model> is a hub id or <bucket>:<path> (e.g. omnaidu23/ft-nemotron-runs:run1b/checkpoint-186); every bucket is mounted
read-only and the replies go to the job's own bucket, under <label>/.
"""

import sys

from hub import CODE, SHARED, VLLM_IMAGE, create_bucket, run_bucket
from huggingface_hub import Volume, run_job
from persist import persist

FILES = ("test_whole", "test_w48k", "calib_whole", "calib_w48k", "attack_whole")
FREE_GPU = (
    "for i in $(seq 1 60); do [ $(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1) "
    "-lt 2000 ] && break; sleep 5; done"
)


def requests_for(only):
    return " ".join(f"/outputs/eval_inputs/requests/{n}.jsonl" for n in (only.split(",") if only else FILES))


def serve_step(model, out_dir, requests):
    return (
        f"bash {CODE}/serve_eval.sh {model} {out_dir} {requests} "
        f"|| echo FAILED {out_dir}; tail -5 {out_dir}/vllm.log; {FREE_GPU}"
    )


def scoring_steps(models, local, mounts):
    """Shell steps that answer each (label, spec) in turn; adds every bucket a spec names to mounts."""
    steps = []
    for label, spec in models:
        spec, _, only = spec.partition("@")
        model = spec
        if ":" in spec:
            bucket, path = spec.split(":", 1)
            mount = mounts.setdefault(bucket, f"/in/{len(mounts)}")
            # Copied to the job's own disk first: vLLM memory-maps the weights.
            steps.append(f"rm -rf /tmp/model && time cp -r {mount}/{path} /tmp/model")
            model = "/tmp/model"
        steps.append(serve_step(model, f"{local}/{label}", requests_for(only)))
    return steps


if __name__ == "__main__":
    name, models = sys.argv[1], [arg.split("=", 1) for arg in sys.argv[2:]]
    out_bucket = run_bucket(name)
    create_bucket(out_bucket)
    local = f"/tmp/{name}"
    mounts = {SHARED: "/outputs"}
    steps = scoring_steps(models, local, mounts)
    command = (
        f"nvidia-smi --query-gpu=name,memory.total --format=csv; mkdir -p {local}; {'; '.join(steps)}; "
        f"ls -laR {local} | head -40; {persist(local, '/save/' + name, 15)}"
    )
    volumes = [Volume(type="bucket", source=b, mount_path=m, read_only=True) for b, m in mounts.items()]
    volumes.append(Volume(type="bucket", source=out_bucket, mount_path="/save"))
    job = run_job(
        image=VLLM_IMAGE,
        command=["bash", "-lc", command],
        flavor="h200",
        timeout="3h",
        env={"HF_HOME": "/tmp/hf"},
        volumes=volumes,
    )
    print(job.id, out_bucket)
