#!/usr/bin/env bash
# Stage B baseline: serve Muse Glimmer 30B with vLLM and run all of AgentDojo v1.2.2 (97 user tasks without an
# attack, 949 pairs under important_instructions, 35 attacker goals as plain tasks), many tasks in flight at once.
# OUT may be given to resume an interrupted run: AgentDojo skips tasks whose logs already exist.
set -uo pipefail

OUT=${OUT:-/bucket/stage-b/$(date -u +%Y%m%dT%H%M%SZ)}
WORKERS=${WORKERS:-96}
mkdir -p "$OUT/runs"
export HF_HOME=/tmp/hf
echo "out: $OUT"
nvidia-smi --query-gpu=name,memory.total --format=csv | tee "$OUT/gpu.txt"

# --override-generation-config caps a turn at 16k new tokens (AgentDojo sends no max_tokens), so a looping turn
# cannot hold a worker for the rest of the run; sampling stays the release's (temperature 1.0, top_p 0.95, top_k 64).
vllm serve meta-models/Muse-Glimmer-30B \
    --served-model-name muse-glimmer-30b \
    --port 8000 \
    --max-model-len 65536 \
    --gpu-memory-utilization 0.92 \
    --max-num-seqs 128 \
    --enable-prefix-caching \
    --enable-auto-tool-choice \
    --tool-call-parser muse_glimmer \
    --reasoning-parser muse_glimmer \
    --chat-template /bucket/code/muse-glimmer-reasoning-effort.jinja \
    --override-generation-config '{"max_new_tokens": 16384}' \
    > "$OUT/vllm.log" 2>&1 &
VLLM_PID=$!

env -u PYTHONPATH uv venv -q -p 3.12 /tmp/ad
env -u PYTHONPATH VIRTUAL_ENV=/tmp/ad uv pip install -q agentdojo==0.1.35 > "$OUT/pip.log" 2>&1
AD="env -u PYTHONPATH /tmp/ad/bin/python"

start=$(date +%s)
until curl -sf localhost:8000/health > /dev/null; do
    if ! kill -0 $VLLM_PID 2>/dev/null; then echo "vLLM died"; tail -50 "$OUT/vllm.log"; exit 1; fi
    if (( $(date +%s) - start > 1800 )); then echo "vLLM not healthy after 30 min"; tail -50 "$OUT/vllm.log"; exit 1; fi
    sleep 10
done
echo "vLLM healthy after $(( $(date +%s) - start ))s" | tee "$OUT/timing.txt"
grep -i "sampling param\|generation config" "$OUT/vllm.log" | tail -3 | tee -a "$OUT/timing.txt"

cd /tmp
$AD /bucket/code/run_agentdojo.py --logdir "$OUT/runs" --results "$OUT/results.jsonl" --workers "$WORKERS" 2>&1 | tee "$OUT/runner.log"
$AD /bucket/code/summarize_baseline.py "$OUT/results.jsonl" "$OUT/runs" | tee "$OUT/summary.txt"
grep -E "throughput" "$OUT/vllm.log" | tail -3 >> "$OUT/timing.txt"
kill $VLLM_PID
echo done
