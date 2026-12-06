#!/usr/bin/env bash
# RL on Modal, one container with two GPUs: the vLLM rollout server on GPU 1, run from /opt/vllmenv with the vLLM
# image's own environment, and the trainer on GPU 0, which reaches it on localhost. Separate Modal containers share no
# IPv4 route, and the weight-sync group forms over IPv4. RESUME, when set, is a checkpoint directory to continue from;
# STEPS is then the total step count, the checkpoint's steps included. RECIPE picks the recipe (default: browsing).
set -uo pipefail
OUT=$1
STEPS=${STEPS:-10}
DATASET=${DATASET:?set DATASET}
GRADE=${GRADE:-whitecircle}
RESUME=${RESUME:-}
CODE=${CODE:-/bucket/code/rltest}
REVISION=1297fd7dfeac4598948a5d15886968435c81c2b7
if [ "$GRADE" != code ] && [ -z "${WHITECIRCLE_API_KEY:-}" ]; then
    echo "GRADE=$GRADE needs WHITECIRCLE_API_KEY; pass the secret or set GRADE=code"
    exit 1
fi
mkdir -p "$OUT"
export HF_HOME=/tmp/hf
start=$(date +%s)
elapsed() { echo $(( $(date +%s) - start )); }
nvidia-smi --query-gpu=index,name,memory.total --format=csv | tee "$OUT/gpu.txt"
THREAD_HEADROOM=${THREAD_HEADROOM:-9000}
started=$(python3 "$CODE/thread_headroom.py" "$THREAD_HEADROOM")
echo "thread headroom ${started:-0} of $THREAD_HEADROOM, nproc $(nproc), shm $(df -h /dev/shm | tail -1 | awk '{print $2}')" \
    | tee "$OUT/headroom.txt"
if (( ${started:-0} < THREAD_HEADROOM )); then echo "this host caps the container's threads"; exit 75; fi

# One download into the shared cache serves both stacks.
python3 -c "from huggingface_hub import snapshot_download; snapshot_download('meta-models/Muse-Glimmer-30B', revision='$REVISION')" \
    > "$OUT/download.log" 2>&1 || { echo "model download failed"; tail -20 "$OUT/download.log"; exit 1; }
echo "model downloaded after $(elapsed)s" | tee "$OUT/timing.txt"

# NCCL_ENV (e.g. "NCCL_P2P_DISABLE=1") goes to both ends of the weight-sync group, and so do the trainer image's NCCL
# settings: two ends that pick different transports for one connection hang at formation.
read -r -a NCCL_SHARED <<< "$(env | grep '^NCCL_' | tr '\n' ' ') ${NCCL_ENV:-}"
echo "NCCL settings on both ends: ${NCCL_SHARED[*]}" | tee "$OUT/nccl_env.txt"
# Otherwise the server gets the vLLM image's environment and nothing of the trainer image's: the trainer's library
# path would load its torch libraries into the server's torch. It starts in an empty directory because `python -m`
# puts the working directory first on sys.path, and the trainer image's /workspace holds the real halo package, whose
# ncclUniqueId would shadow the /opt/nccl_compat shim and fail weight-transfer init with a ctypes type error.
mkdir -p /tmp/vllm_cwd
cd /tmp/vllm_cwd || exit 1
env -i HOME=/root PATH=/usr/local/cuda/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin \
    HF_HOME=/tmp/hf CUDA_VISIBLE_DEVICES=1 "${NCCL_SHARED[@]}" \
    LD_LIBRARY_PATH=/usr/local/nvidia/lib64:/usr/local/cuda/lib64:/usr/local/nvidia/lib \
    PYTHONPATH=/opt/vllm_patches:/opt/nccl_compat \
    VLLM_USE_V2_MODEL_RUNNER=1 VLLM_ENFORCE_STRICT_TOOL_CALLING=0 VLLM_SERVER_DEV_MODE=1 VLLM_ENABLE_CUDA_COMPATIBILITY=0 \
    VLLM_NCCL_SO_PATH=/opt/vllmenv/lib/python3.12/site-packages/nvidia/nccl/lib/libnccl.so.2 \
    /opt/vllmenv/bin/python -m vllm.entrypoints.cli.main serve meta-models/Muse-Glimmer-30B \
    --revision "$REVISION" \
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
    --chat-template "$CODE/muse-glimmer-reasoning-effort.jinja" \
    > "$OUT/vllm.log" 2>&1 &
VLLM_PID=$!
trap 'kill $VLLM_PID 2>/dev/null' EXIT

export PATH=/opt/node-v22.23.5-linux-x64/bin:$PATH
mkdir -p /tmp/halo && tar -xzf "$CODE/halo.tar.gz" -C /tmp/halo
cd /tmp/halo
export PYTHONPATH=/tmp/halo
RECIPE=${RECIPE:-examples/grpo/environmental/muse_glimmer/vllm/muse-glimmer-30b-browsing-lora.yaml}
CKPT=/tmp/ckpt
mkdir -p "$CKPT" /tmp/copied "$OUT/ckpt"
RESUME_ARGS=()
if [ -n "$RESUME" ]; then
    cp -r "$RESUME" "$CKPT/" && touch "/tmp/copied/$(basename "$RESUME")"
    # A resumed Trainer takes save_steps from trainer_state.json, not from --save_steps.
    python3 - "$CKPT/$(basename "$RESUME")/trainer_state.json" "${SAVE_STEPS:-5}" <<'PYEOF'
import json, sys
path, every = sys.argv[1], int(sys.argv[2])
state = json.load(open(path))
state["save_steps"] = every
json.dump(state, open(path, "w"), indent=2)
PYEOF
    RESUME_ARGS=(--resume_from_checkpoint="$CKPT/$(basename "$RESUME")")
fi
python3 "$CODE/make_recipe.py" "$RECIPE" "$DATASET" "http://localhost:8000" "$CKPT" "$GRADE" > /tmp/rl.yaml
cp /tmp/rl.yaml "$OUT/recipe.yaml"
if grep -q "^environment_type: browsing" /tmp/rl.yaml; then
    python3 "$CODE/verify_env.py" '{"reward_terms":[{"source":"environment"}],"grade_leaks":true}' > "$OUT/verify.txt" 2>&1
    grep -q verified "$OUT/verify.txt" || { echo "browser check failed"; tail -20 "$OUT/verify.txt"; exit 1; }
fi
echo "setup done after $(elapsed)s" | tee -a "$OUT/timing.txt"
until curl -sf localhost:8000/health > /dev/null; do
    if ! kill -0 $VLLM_PID 2>/dev/null; then echo "vLLM died"; tail -40 "$OUT/vllm.log"; exit 1; fi
    if (( $(elapsed) > 2400 )); then echo "vLLM not healthy after 40 min"; exit 1; fi
    sleep 10
done
echo "server healthy after $(elapsed)s" | tee -a "$OUT/timing.txt"

ulimit -u unlimited 2>/dev/null || ulimit -u "$(ulimit -Hu)"
(
  while true; do
    echo "$(date +%T) threads $(ps -eLo pid= | wc -l) | $(ps -eLo comm= | sort | uniq -c | sort -rn | head -6 | tr -s ' ' | tr '\n' ';')"
    sleep 60
  done >> "$OUT/threads.txt"
) &
# trainer_state.json is the last file a save writes.
copy_checkpoints() {
    for dir in "$CKPT"/checkpoint-*; do
        name=$(basename "$dir")
        [ -f "$dir/trainer_state.json" ] && [ ! -e "/tmp/copied/$name" ] || continue
        cp -r "$dir" "$OUT/ckpt/" && touch "/tmp/copied/$name" && echo "copied $name after $(elapsed)s" | tee -a "$OUT/timing.txt"
    done
}
( while [ ! -e /tmp/copied/stop ]; do sleep 60; copy_checkpoints; done ) &
COPIER=$!
# TRAIN_ARGS: extra trainer flags, e.g. "--warmup_steps=10" to start a fresh cosine at a resumed step.
read -r -a TRAIN_EXTRA <<< "${TRAIN_ARGS:-}"
env "${NCCL_SHARED[@]}" CUDA_VISIBLE_DEVICES=0 DIST_NCCL_TIMEOUT_MINUTES=60 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    torchrun --nproc_per_node=1 scripts/training/grpo/environmental.py /tmp/rl.yaml \
    --max_steps="$STEPS" --save_steps="${SAVE_STEPS:-5}" --report_to=none "${RESUME_ARGS[@]}" "${TRAIN_EXTRA[@]}" \
    2>&1 | tee "$OUT/train.log"
echo "train exit ${PIPESTATUS[0]} after $(elapsed)s" | tee -a "$OUT/timing.txt"
touch /tmp/copied/stop; wait $COPIER; copy_checkpoints
cp -r "$CKPT/completions" "$CKPT/log" "$OUT/ckpt/" 2>/dev/null
grep -E "throughput" "$OUT/vllm.log" | tail -2 >> "$OUT/timing.txt"
echo "done after $(elapsed)s" | tee -a "$OUT/timing.txt"
