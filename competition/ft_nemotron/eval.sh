#!/usr/bin/env bash
# The ft-nemotron eval in one command: rebuild the test set from CUAD, answer it with one model and score the replies.
# Usage: bash competition/ft_nemotron/eval.sh <model: hub id or local path> <out dir>
# Runs in Halo's vLLM image (public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0) on one H200, with no token: it downloads
# CUAD_v1.json (checked by SHA-256) and the model. Decoding is greedy, so a repeat differs only by GPU nondeterminism.
# Prints macro-F1 on the 102 test contracts (whole and in 48k-character windows), the hidden-instruction test and the
# auto-accept operating points; every request, reply and score stays under <out dir>. From a host, in a checkout:
#   docker run --rm --gpus all --ipc=host --entrypoint bash -v "$PWD:/repo:ro" -v /tmp/ftn-eval:/out \
#     public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0 /repo/competition/ft_nemotron/eval.sh <model> /out/<label>
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1

model=$1
out=$2
here=$(cd "$(dirname "$0")" && pwd)
data=$out/data requests=$out/requests
mkdir -p "$data" "$requests"

python3 "$here/cuad.py" "$data"
python3 "$here/injection.py" "$data/test.jsonl" "$data/attacks.jsonl" --wordings paper
for split in test calib; do
  python3 "$here/prompts.py" "$data/$split.jsonl" "$data/categories.json" "$requests/${split}_whole.jsonl" --canonical
  python3 "$here/prompts.py" "$data/$split.jsonl" "$data/categories.json" "$requests/${split}_w48k.jsonl" --canonical \
    --chunk-chars 48000
done
python3 "$here/prompts.py" "$data/attacks.jsonl" "$data/categories.json" "$requests/attack_whole.jsonl" --canonical

bash "$here/serve_eval.sh" "$model" "$out/replies" "$requests"/{test,calib}_{whole,w48k}.jsonl \
  "$requests/attack_whole.jsonl"
bash "$here/score_seeds.sh" "$data" "$data/attacks.jsonl" - "$out" model="$out/replies"
cat "$out/scores/attack_model.txt"
grep -A3 "^per_clause clause_checked" "$out/scores/op_model.txt"
