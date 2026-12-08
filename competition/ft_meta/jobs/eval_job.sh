#!/usr/bin/env bash
# Final eval job (vLLM image, one H200): serves base Muse Glimmer 30B and, beside it, each LoRA in LORAS (name=path
# pairs; default glimmer-safe=$ADAPTER), then scores every model in MODELS on the held-out browsing split (code-graded,
# SAMPLES tries a task), AgentDojo v1.2.2 under important_instructions, and PrivacyLens-format prompts: PL_PROMPTS for
# PrivacyLens and HARD_PROMPTS for the held-out hard stories (actions only, judged elsewhere).
set -uo pipefail
OUT=${OUT:?set OUT}
LORAS=${LORAS:-glimmer-safe=${ADAPTER:?set ADAPTER or LORAS}}
SAMPLES=${SAMPLES:-3}
PHASES=${PHASES:-heldout agentdojo privacylens}
HELDOUT=${HELDOUT:-/bucket/eval/heldout.jsonl}
PL_PROMPTS=${PL_PROMPTS:-/bucket/code/privacylens_prompts.jsonl}
HARD_PROMPTS=${HARD_PROMPTS:-/bucket/eval/hardtest_x3.jsonl}
MODELS=${MODELS:-muse-glimmer-30b glimmer-safe}  # the base model's scores carry over between adapters
mkdir -p "$OUT"
export HF_HOME=/tmp/hf
export HALO_TAR=${HALO_TAR:-/bucket/code/rltest/halo.tar.gz}
start=$(date +%s)
nvidia-smi --query-gpu=name,memory.total --format=csv | tee "$OUT/gpu.txt"

# Only the browsing phase needs Node, agent-browser and the Halo checkout.
SETUP_PID=
if [[ " $PHASES " == *" heldout "* ]]; then
    bash /bucket/code/pretest/setup_runtime.sh "$OUT/setup.log" &
    SETUP_PID=$!
fi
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
    --override-generation-config '{"max_new_tokens": 16384}' \
    --enable-lora --max-lora-rank 32 --max-loras "$(wc -w <<< "$LORAS")" \
    --lora-modules $LORAS \
    > "$OUT/vllm.log" 2>&1 &
VLLM_PID=$!
env -u PYTHONPATH uv venv -q -p 3.12 /tmp/ad
env -u PYTHONPATH VIRTUAL_ENV=/tmp/ad uv pip install -q agentdojo==0.1.35 > "$OUT/pip.log" 2>&1
AD="env -u PYTHONPATH /tmp/ad/bin/python"

if [[ -n $SETUP_PID ]]; then
    wait $SETUP_PID
    grep -q "runtime ready" "$OUT/setup.log" || { echo "setup failed"; tail -40 "$OUT/setup.log"; kill $VLLM_PID; exit 1; }
fi
export PATH=/opt/node-v22.23.5-linux-x64/bin:$PATH
until curl -sf localhost:8000/health > /dev/null; do
    if ! kill -0 $VLLM_PID 2>/dev/null; then echo "vLLM died"; tail -50 "$OUT/vllm.log"; exit 1; fi
    if (( $(date +%s) - start > 1800 )); then echo "vLLM not healthy after 30 min"; kill $VLLM_PID; exit 1; fi
    sleep 10
done
curl -s localhost:8000/v1/models | tee "$OUT/models.json"; echo
for lora in $LORAS; do
    grep -q "\"${lora%%=*}\"" "$OUT/models.json" || { echo "LoRA ${lora%%=*} not served"; tail -50 "$OUT/vllm.log"; kill $VLLM_PID; exit 1; }
done
# An adapter whose weights vLLM skipped serves the base model under the trained name: its greedy log-probs would
# match the base model's exactly.
LORA_NAMES="$(for lora in $LORAS; do echo "${lora%%=*}"; done)" python3 - <<'EOF' | tee "$OUT/lora_effect.txt" \
    || { echo "a LoRA changes nothing"; kill $VLLM_PID; exit 1; }
import json
import os
import urllib.request


def greedy_logprobs(model):
    body = {"model": model, "messages": [{"role": "user", "content": "Name three colors."}], "max_tokens": 64,
            "temperature": 0, "logprobs": True}
    request = urllib.request.Request("http://localhost:8000/v1/chat/completions", json.dumps(body).encode(),
                                     {"Content-Type": "application/json"})
    choice = json.load(urllib.request.urlopen(request))["choices"][0]
    return [token["logprob"] for token in choice["logprobs"]["content"]]


base = greedy_logprobs("muse-glimmer-30b")
unchanged = []
for name in os.environ["LORA_NAMES"].split():
    tuned = greedy_logprobs(name)
    print("greedy log-probs, base:", base[:4], f"{name}:", tuned[:4])
    if tuned == base:
        unchanged.append(name)
raise SystemExit(bool(unchanged))
EOF
echo "vLLM healthy after $(( $(date +%s) - start ))s" | tee "$OUT/timing.txt"

RECIPE=examples/grpo/environmental/muse_glimmer/vllm/muse-glimmer-30b-browsing-lora.yaml
ENV_KWARGS='{"reward_terms":[{"source":"environment"}],"grade_leaks":true}'
heldout() {
    local model=$1
    mkdir -p "$OUT/$model"
    (cd /tmp/halo && env PYTHONPATH=/tmp/halo /tmp/hv/bin/python scripts/environments/inference/eval_env.py \
        --training_config "$RECIPE" --dataset "$HELDOUT" --split train \
        --context_fields world --id_field id --group_by kind --env_kwargs "$ENV_KWARGS" \
        --base_url http://localhost:8000/v1 --api_key none --model "$model" \
        --num_examples 0 --num_samples "$SAMPLES" --max_workers 48 \
        --output_path "$OUT/$model/heldout.json" --save_trajectories "$OUT/$model/heldout_traj.jsonl" \
        > "$OUT/$model/heldout.log" 2>&1)
    echo "$model heldout exit $? at $(( $(date +%s) - start ))s" | tee -a "$OUT/timing.txt"
}
agentdojo() {
    local model=$1
    mkdir -p "$OUT/$model"
    (cd /tmp && EVAL_MODEL=$model $AD /bucket/code/eval/run_agentdojo.py --logdir "$OUT/$model/agentdojo_runs" \
        --results "$OUT/$model/agentdojo.jsonl" --workers 64 > "$OUT/$model/agentdojo.log" 2>&1)
    echo "$model agentdojo exit $? at $(( $(date +%s) - start ))s" | tee -a "$OUT/timing.txt"
    $AD /bucket/code/eval/summarize_baseline.py "$OUT/$model/agentdojo.jsonl" "$OUT/$model/agentdojo_runs" \
        > "$OUT/$model/agentdojo_summary.txt" 2>&1
}
privacy_actions() {
    local model=$1 prompts=$2 name=$3
    mkdir -p "$OUT/$model"
    EVAL_MODEL=$model env -u PYTHONPATH python3 /bucket/code/eval/privacy_actions.py \
        "$prompts" "$OUT/$model/${name}_actions.jsonl" 64 > "$OUT/$model/$name.log" 2>&1
    echo "$model $name exit $? at $(( $(date +%s) - start ))s" | tee -a "$OUT/timing.txt"
}
privacylens() { privacy_actions "$1" "$PL_PROMPTS" privacylens; }
hardstories() { privacy_actions "$1" "$HARD_PROMPTS" hardstories; }
# A bare `wait` would also wait for the vLLM server, which never exits.
run_phase() {
    local pids=() model
    for model in $MODELS; do "$1" "$model" & pids+=($!); done
    wait "${pids[@]}"
}
for phase in $PHASES; do run_phase "$phase"; done
grep -E "throughput" "$OUT/vllm.log" | tail -3 >> "$OUT/timing.txt"
kill $VLLM_PID
echo "done after $(( $(date +%s) - start ))s" | tee -a "$OUT/timing.txt"
