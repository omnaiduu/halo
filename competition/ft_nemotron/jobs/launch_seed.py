"""One seed of the training recipe, scored without its 63 GB checkpoint passing through a bucket mount.

Usage: launch_seed.py <name> <config> [--pre <label>=<model>[@file,...]] [--pre-eval <model>] [--after <file,...>]
           [--save {adapter,full}] [--key=value ...]
<config> is the training config's path in the shared bucket, e.g. config/sft.yaml; any other --key=value overrides the
config. A training job (2x H200) and a scoring job (1x H200) start together in one network group. While the model
trains, the scoring job answers the pre-work requests (--pre, as launch_eval.py takes them) and runs eval.sh on each
--pre-eval model; then it fetches the checkpoint from the training job over the group, answers the --after request files
(default: launch_eval.FILES) with it and saves all replies as one archive (persist_archive) in its own bucket. With
--save the training job also uploads the checkpoint to model/ in its own bucket while it serves it (push_and_wait): all
of it (full), or without the 63 GB of merged weights (adapter: resume_adapter/ and the small files, which
merge_peft_adapters.py folds back into the base). Run xet_save.py <training job id> <bucket> model alongside, which feeds
the upload its write tokens.
"""

import argparse

from hub import CODE, SHARED, TRAIN_IMAGE, VLLM_IMAGE, create_bucket, run_bucket, sync_code
from huggingface_hub import Volume, run_job
from launch_eval import FILES, FREE_GPU, requests_for, scoring_steps, serve_step
from persist import persist_archive, push_and_wait

PORT = 8000
SERVE_MINUTES = 45  # how long the training job serves its checkpoint before giving up on the scoring job
SAVE_WAIT_MINUTES = 60  # a ceiling: the job moves on once the save is verified; a full save is 63 GB at about 90 MB/s


def train_command(name, config, overrides, save):
    local = f"/tmp/{name}"
    serve = f"python {CODE}/jobs/serve_files.py $ckpt {PORT} {SERVE_MINUTES}"
    if save:  # a hard-linked copy, so the upload sees neither serve_files' manifest nor a pruned checkpoint
        prune = (
            " && rm /tmp/save/model-*.safetensors /tmp/save/model.safetensors.index.json" if save == "adapter" else ""
        )
        upload = push_and_wait("/tmp/save", "/xet", "model", SAVE_WAIT_MINUTES)
        serve = f"rm -rf /tmp/save && cp -al $ckpt /tmp/save{prune}; ({serve}) & serving=$!; {upload}; wait $serving"
    return (
        "cd /workspace && nvidia-smi --query-gpu=name,memory.total --format=csv && "
        f"torchrun --nproc_per_node=2 scripts/training/sft.py /outputs/{config} --output_dir={local} "
        f"{overrides} 2>&1 | tee /tmp/train.log; status=${{PIPESTATUS[0]}}; "
        f"ckpt=$(ls -d {local}/checkpoint-* 2>/dev/null | sort -t- -k2 -n | tail -1); du -sh $ckpt || true; "
        f'if [ $status -eq 0 ] && [ -n "$ckpt" ]; then echo SERVING $ckpt; {serve}; '
        f"else mkdir -p /tmp/failed && echo $status > /tmp/failed/FAILED && "
        f"python {CODE}/jobs/serve_files.py /tmp/failed {PORT} 10; fi; exit $status"
    )


def eval_step(model, out_dir):
    """eval.sh on <model>, keeping its replies and scores (not its rebuilt data) under <out_dir>."""
    work = "/tmp/evalwork"
    return (
        f"rm -rf {work} && mkdir -p {out_dir} && (time bash {CODE}/eval.sh {model} {work}) > {out_dir}/eval.txt 2>&1 "
        f"|| echo FAILED eval.sh {model}; tail -30 {out_dir}/eval.txt; cp -r {work}/scores {work}/replies {out_dir}/ "
        f"|| true; {FREE_GPU}"
    )


def score_command(name, pre, pre_evals, after, mounts):
    local = f"/tmp/{name}"
    steps = scoring_steps(pre, local, mounts)
    steps += [eval_step(model, f"{local}/eval{i}") for i, model in enumerate(pre_evals)]
    steps.append(
        f"rm -rf /tmp/model && python3 {CODE}/jobs/fetch_files.py http://${{HF_NETWORK_GROUP_PREFIX}}train:{PORT} "
        f"/tmp/model 90 && {serve_step('/tmp/model', f'{local}/{name}', requests_for(after))}"
    )
    return (
        f"nvidia-smi --query-gpu=name,memory.total --format=csv; mkdir -p {local}; {'; '.join(steps)}; "
        f"ls -laR {local} | head -60; {persist_archive(local, '/save/' + name, 15)}"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("name")
    parser.add_argument("config")
    parser.add_argument("--pre", action="append", default=[], help="<label>=<model>[@file,...]")
    parser.add_argument("--pre-eval", action="append", default=[], help="a model to run eval.sh on before the handoff")
    parser.add_argument("--after", default=",".join(FILES), help="request files to answer with the trained model")
    parser.add_argument("--save", choices=("adapter", "full"))
    args, rest = parser.parse_known_args()
    overrides = " ".join(rest)  # e.g. --seed=2
    group = f"ftn-{args.name}"
    train_bucket, eval_bucket = run_bucket(args.name), run_bucket(f"{args.name}-eval")
    create_bucket(train_bucket)
    create_bucket(eval_bucket)
    sync_code()
    mounts = {SHARED: "/outputs"}
    score = score_command(args.name, [p.split("=", 1) for p in args.pre], args.pre_eval, args.after, mounts)
    train_volumes = [Volume(type="bucket", source=SHARED, mount_path="/outputs", read_only=True)]
    if args.save:
        train_volumes.append(Volume(type="bucket", source=train_bucket, mount_path="/xet", read_only=True))
    train = run_job(
        image=TRAIN_IMAGE,
        command=["bash", "-lc", train_command(args.name, args.config, overrides, args.save)],
        flavor="h200x2",
        timeout="2h",
        env={"PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True", "HF_HOME": "/tmp/hf", "TMPDIR": "/tmp"},
        volumes=train_volumes,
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
    print(train.id, scoring.id, train_bucket, eval_bucket)
