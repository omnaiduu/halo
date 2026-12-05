#!/usr/bin/env bash
# RL test, server job: serves Muse Glimmer 30B with the flags environmental GRPO's weight push and log-probs need, and
# stops once the trainer job (alias "trainer", liveness on port 9000) has been seen and then stays gone for 3 minutes.
set -uo pipefail
OUT=$1
# With the bucket mounted read-only (one writer per bucket), LOG=/tmp/vllm.log keeps the log on the job's disk; it also
# goes to the job's own output, which hf jobs logs reads.
LOG=${LOG:-$OUT/vllm.log}
mkdir -p "$(dirname "$LOG")" 2>/dev/null || true
export HF_HOME=/tmp/hf
vllm serve meta-models/Muse-Glimmer-30B \
    --revision 1297fd7dfeac4598948a5d15886968435c81c2b7 \
    --port 8000 \
    --dtype auto \
    --gpu-memory-utilization 0.85 \
    --max-model-len 65536 \
    --weight-transfer-config '{"backend": "nccl"}' \
    --moe-backend triton \
    --return-tokens-as-token-ids \
    --logprobs-mode processed_logprobs \
    --enable-prefix-caching \
    --enable-auto-tool-choice \
    --tool-call-parser muse_glimmer \
    --reasoning-parser muse_glimmer \
    --chat-template /bucket/code/rltest/muse-glimmer-reasoning-effort.jinja \
    > >(tee "$LOG") 2>&1 &
VLLM_PID=$!
TRAINER="${HF_NETWORK_GROUP_PREFIX:-}trainer:9000"
seen=0; missing=0; start=$(date +%s)
while kill -0 $VLLM_PID 2>/dev/null; do
    if curl -sf -m 5 "http://$TRAINER/" > /dev/null; then seen=1; missing=0; else missing=$((missing + 1)); fi
    if (( seen && missing >= 6 )); then echo "trainer gone, stopping"; break; fi
    if (( !seen && $(date +%s) - start > 2700 )); then echo "no trainer after 45 min, stopping"; break; fi
    sleep 30
done
grep -E "throughput" "$LOG" | tail -3
kill $VLLM_PID 2>/dev/null
echo "server done"
