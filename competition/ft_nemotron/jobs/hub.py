"""Where the ft-nemotron jobs run on Hugging Face Jobs: the namespace, its private buckets and the two Halo images."""

import os
import subprocess
import sys

NAMESPACE = "omnaidu23"
# Config, training data, request files and the job code; every job mounts it read-only at /outputs.
SHARED = f"{NAMESPACE}/ft-nemotron-runs"
CODE = "/outputs/eval_inputs/code"
TRAIN_IMAGE = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"
VLLM_IMAGE = "public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0"
HF_CLI = os.path.join(os.path.dirname(sys.executable), "hf")  # the hf CLI installed beside this interpreter


def run_bucket(name):
    """The private bucket a job named <name> writes to: one writer per bucket."""
    return f"{NAMESPACE}/ft-nemotron-{name}"


def create_bucket(bucket):
    subprocess.run([HF_CLI, "buckets", "create", bucket, "--private", "--exist-ok"], check=True, capture_output=True)
