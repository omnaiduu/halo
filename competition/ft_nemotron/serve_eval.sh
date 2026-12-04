#!/usr/bin/env bash
# Serve a Lightning checkpoint with vLLM on this machine and answer harness request files with it.
# Usage: bash competition/ft_nemotron/serve_eval.sh <model path or hub id> <out dir> <requests.jsonl>...
# Runs in Halo's vLLM image (public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0). Each request file's replies land in
# <out dir>/<file name>, in the harness's raw-reply format with the top-5 token log-probabilities. Set TOKENIZER to
# load the tokenizer from elsewhere, for a checkpoint saved without one.
set -euo pipefail

model=$1
out=$2
shift 2
here=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$out"

vllm serve "$model" ${TOKENIZER:+--tokenizer "$TOKENIZER"} --served-model-name lightning --port 8000 \
  --max-model-len 98304 --mamba-ssm-cache-dtype float32 --gpu-memory-utilization 0.90 --max-logprobs 5 \
  > "$out/vllm.log" 2>&1 &
server=$!
# Wait for the server to exit, so a second call on the same GPU starts with its memory free.
trap 'kill $server 2>/dev/null; wait $server 2>/dev/null || true' EXIT

until python3 -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')" 2> /dev/null; do
  kill -0 $server 2>/dev/null || { tail -50 "$out/vllm.log"; exit 1; }
  sleep 10
done

for requests in "$@"; do
  python3 "$here/run_api.py" --requests "$requests" --out "$out/$(basename "$requests")" --model lightning \
    --base-url http://localhost:8000/v1 --top-logprobs 5 --concurrency 32 --max-tokens 8000
done
