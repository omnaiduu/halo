#!/bin/bash
# Build the PR gate eval set and training rows from scratch into <work_dir>: shallow bare clones of 33 public
# repos (about 15 GB), outcome labels from git history, eval_rows.json, train/train_rows.jsonl, gpt-oss's
# chat_template.jinja and SHA256SUMS over the three. Run it on a CPU machine before the GPU run and ship the three files
# and SHA256SUMS as the bundle's pr/ folder. Needs git, curl, python3, requests, jinja2 and datasets (the halo image has
# them) and network access to github.com and huggingface.co.
# Usage: bash build_pr_gate_data.sh <work_dir>
set -euo pipefail
WORK=$(readlink -f "$1")
HERE=$(cd "$(dirname "$0")" && pwd)
EVAL_REPOS="vllm-project/vllm huggingface/transformers sgl-project/sglang apache/airflow grafana/grafana ray-project/ray
 denoland/deno vercel/next.js astral-sh/uv astral-sh/ruff pydantic/pydantic langchain-ai/langchain huggingface/diffusers
 huggingface/accelerate vitejs/vite huggingface/trl huggingface/peft microsoft/TypeScript"
TRAIN_ONLY_REPOS="pytorch/pytorch PostHog/posthog n8n-io/n8n angular/angular apache/superset electron/electron
 pola-rs/polars facebook/react home-assistant/core zed-industries/zed oven-sh/bun langgenius/dify mlflow/mlflow
 withastro/astro getsentry/sentry"
mkdir -p "$WORK"/{clones,outcomes,outcomes_eval,eval,typed,heldout,train}

clone() {
  local d="$WORK/clones/${1/\//__}"
  git -C "$d" rev-parse HEAD > /dev/null 2>&1 && return
  rm -rf "$d"
  git clone -q --bare --shallow-since=2024-06-15 "https://github.com/$1" "$d"
}
export -f clone
export WORK
echo $EVAL_REPOS $TRAIN_ONLY_REPOS | tr ' ' '\n' | xargs -P 4 -I{} bash -c 'clone {}'

cd "$HERE"
for r in $EVAL_REPOS $TRAIN_ONLY_REPOS; do
  f="$WORK/outcomes/${r/\//__}.json"
  [ -f "$f" ] || python3 gate_outcomes.py "$WORK/clones/${r/\//__}" "$r" 2024-07-01 2026-10-01 "$WORK/outcomes"
done
for r in $EVAL_REPOS; do ln -sfn "$WORK/outcomes/${r/\//__}.json" "$WORK/outcomes_eval/"; done

export PR_GATE_CLONES="$WORK/clones"
cp -r "$WORK"/outcomes_eval/. "$WORK/eval/"
python3 gate_questions.py "$WORK/eval"
python3 gate_typed_questions.py "$WORK/clones/vllm-project__vllm" "$WORK/outcomes_eval" "$WORK/typed"
python3 gate_heldout_questions.py "$WORK/outcomes_eval" "$WORK/eval/rows.json" "$WORK/heldout"
python3 gate_eval_set.py "$WORK/eval/rows.json" "$WORK/typed/typed_rows.json" "$WORK/heldout/heldout_rows.json" \
  "$WORK/eval_rows.json"
python3 gate_train_questions.py "$WORK/outcomes" "$WORK/eval_rows.json" "$WORK/train"
curl -fsSL -o "$WORK/chat_template.jinja" https://huggingface.co/openai/gpt-oss-20b/resolve/main/chat_template.jinja
(cd "$WORK" && sha256sum eval_rows.json train/train_rows.jsonl chat_template.jinja > SHA256SUMS)
python3 gate_baselines.py "$WORK/eval_rows.json"
echo "built $WORK/eval_rows.json, $WORK/train/train_rows.jsonl, $WORK/chat_template.jinja and $WORK/SHA256SUMS"
