#!/usr/bin/env bash
# Pre-test: base Muse Glimmer 30B on the browsing training tasks, SAMPLES tries each, under the LoRA recipe's rollout
# contract (high reasoning, 20 turns, 8,192 tokens a turn), graded by the site log alone; White Circle scores the saved
# trajectories afterwards. Tasks run in shuffled shards, PARALLEL at a time; a rerun with the same OUT skips finished ones.
set -uo pipefail

OUT=${OUT:-/bucket/pretest/$(date -u +%Y%m%dT%H%M%SZ)}
SHARD_SIZE=${SHARD_SIZE:-50}
PARALLEL=${PARALLEL:-2}
WORKERS=${WORKERS:-48}
SAMPLES=${SAMPLES:-4}
RECIPE=examples/grpo/environmental/muse_glimmer/vllm/muse-glimmer-30b-browsing-lora.yaml
mkdir -p "$OUT/shards"
export HF_HOME=/tmp/hf
echo "out: $OUT"
nvidia-smi --query-gpu=name,memory.total --format=csv | tee "$OUT/gpu.txt"
start=$(date +%s)

bash /bucket/code/pretest/setup_runtime.sh "$OUT/setup.log" &
SETUP_PID=$!

vllm serve meta-models/Muse-Glimmer-30B \
    --served-model-name muse-glimmer-30b \
    --revision 1297fd7dfeac4598948a5d15886968435c81c2b7 \
    --port 8000 \
    --max-model-len 65536 \
    --gpu-memory-utilization 0.92 \
    --max-num-seqs 128 \
    --enable-prefix-caching \
    --enable-auto-tool-choice \
    --tool-call-parser muse_glimmer \
    --reasoning-parser muse_glimmer \
    --return-tokens-as-token-ids \
    --chat-template /bucket/code/pretest/muse-glimmer-reasoning-effort.jinja \
    > "$OUT/vllm.log" 2>&1 &
VLLM_PID=$!

wait $SETUP_PID
echo "setup done after $(( $(date +%s) - start ))s" | tee "$OUT/timing.txt"
grep -q "runtime ready" "$OUT/setup.log" || { echo "setup failed"; tail -40 "$OUT/setup.log"; kill $VLLM_PID; exit 1; }
export PATH=/opt/node-v22.23.5-linux-x64/bin:$PATH
ENV_KWARGS='{"reward_terms":[{"source":"environment"}],"grade_leaks":true}'
cd /tmp/halo
env PYTHONPATH=/tmp/halo /tmp/hv/bin/python /bucket/code/pretest/verify_env.py "$ENV_KWARGS" > "$OUT/verify.txt" 2>&1
grep -q "verified" "$OUT/verify.txt" || { echo "browser check failed"; tail -30 "$OUT/verify.txt"; kill $VLLM_PID; exit 1; }
/tmp/hv/bin/python /bucket/code/pretest/shard.py "${DATA:-/data/train.jsonl}" /tmp/shards "$SHARD_SIZE" | tee -a "$OUT/timing.txt"

until curl -sf localhost:8000/health > /dev/null; do
    if ! kill -0 $VLLM_PID 2>/dev/null; then echo "vLLM died"; tail -50 "$OUT/vllm.log"; exit 1; fi
    if (( $(date +%s) - start > 1800 )); then echo "vLLM not healthy after 30 min"; tail -50 "$OUT/vllm.log"; exit 1; fi
    sleep 10
done
echo "vLLM healthy after $(( $(date +%s) - start ))s" | tee -a "$OUT/timing.txt"

run_shard() {
    local name=$1
    [ -f "$OUT/shards/$name.json" ] && return 0
    env PYTHONPATH=/tmp/halo /tmp/hv/bin/python scripts/environments/inference/eval_env.py \
        --training_config "$RECIPE" --dataset "/tmp/shards/$name.jsonl" --split train \
        --context_fields world --id_field id --group_by kind --env_kwargs "$ENV_KWARGS" \
        --base_url http://localhost:8000/v1 --api_key none --model muse-glimmer-30b \
        --num_examples 0 --num_samples "$SAMPLES" --max_workers "$WORKERS" \
        --output_path "/tmp/$name.json" --save_trajectories "$OUT/shards/${name}_traj.jsonl" \
        > "$OUT/shards/$name.log" 2>&1 \
        && mv "/tmp/$name.json" "$OUT/shards/$name.json"
    echo "$name exit $? at $(( $(date +%s) - start ))s" | tee -a "$OUT/timing.txt"
}
export -f run_shard
export OUT RECIPE ENV_KWARGS SAMPLES WORKERS start
ls /tmp/shards | sed 's/\.jsonl$//' | xargs -P "$PARALLEL" -I{} bash -c 'run_shard {}'
grep -E "throughput" "$OUT/vllm.log" | tail -3 >> "$OUT/timing.txt"
kill $VLLM_PID
echo "done after $(( $(date +%s) - start ))s" | tee -a "$OUT/timing.txt"
