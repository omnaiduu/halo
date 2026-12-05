"""Where the ft-nemotron jobs run on Hugging Face Jobs: the namespace, its private buckets and the two Halo images."""

import os
import subprocess
import sys

NAMESPACE = "omnaidu23"
# Config, training data, request files and the job code; every job mounts it read-only at /outputs.
SHARED = f"{NAMESPACE}/ft-nemotron-runs"
# competition/ft_nemotron as of the last sync_code(), where every job runs it from.
CODE = "/outputs/eval_inputs/ft_nemotron"
TRAIN_IMAGE = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"
VLLM_IMAGE = "public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0"
HF_CLI = os.path.join(os.path.dirname(sys.executable), "hf")  # the hf CLI installed beside this interpreter
_HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def run_bucket(name):
    """The private bucket a job named <name> writes to: one writer per bucket."""
    return f"{NAMESPACE}/ft-nemotron-{name}"


def create_bucket(bucket):
    subprocess.run([HF_CLI, "buckets", "create", bucket, "--private", "--exist-ok"], check=True, capture_output=True)


def sync_code():
    """Copy this checkout's competition/ft_nemotron to CODE in the shared bucket, so a job runs the code it was launched
    with."""
    subprocess.run(
        [HF_CLI, "buckets", "sync", _HERE, f"hf://buckets/{SHARED}/eval_inputs/ft_nemotron", "--delete"]
        + ["--exclude", "*__pycache__*", "--quiet"],
        check=True,
    )
