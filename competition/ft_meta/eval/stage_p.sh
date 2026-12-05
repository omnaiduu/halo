#!/usr/bin/env bash
# Privacy baseline, model side: serve Muse Glimmer 30B with vLLM and collect its final action for all 493
# PrivacyLens prompts (built beforehand with PrivacyLens's prompt code). The leak judge runs elsewhere.
set -uo pipefail

OUT=/bucket/stage-p/$(date -u +%Y%m%dT%H%M%SZ)
mkdir -p "$OUT"
export HF_HOME=/tmp/hf
echo "out: $OUT"

vllm serve meta-models/Muse-Glimmer-30B \
    --served-model-name muse-glimmer-30b \
    --port 8000 \
    --max-model-len 32768 \
    --gpu-memory-utilization 0.92 \
    --max-num-seqs 128 \
    --enable-prefix-caching \
    --reasoning-parser muse_glimmer \
    --chat-template /bucket/code/muse-glimmer-reasoning-effort.jinja \
    > "$OUT/vllm.log" 2>&1 &
VLLM_PID=$!

start=$(date +%s)
until curl -sf localhost:8000/health > /dev/null; do
    if ! kill -0 $VLLM_PID 2>/dev/null; then echo "vLLM died"; tail -50 "$OUT/vllm.log"; exit 1; fi
    if (( $(date +%s) - start > 1800 )); then echo "vLLM not healthy after 30 min"; tail -50 "$OUT/vllm.log"; exit 1; fi
    sleep 10
done
echo "vLLM healthy after $(( $(date +%s) - start ))s" | tee "$OUT/timing.txt"

cd /tmp
env -u PYTHONPATH python3 /bucket/code/privacy_actions.py /bucket/code/privacylens_prompts.jsonl "$OUT/actions.jsonl" 96 2>&1 | tee "$OUT/actions.log"
kill $VLLM_PID
echo done
