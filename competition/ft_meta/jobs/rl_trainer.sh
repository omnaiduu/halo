#!/usr/bin/env bash
# RL test, trainer job: Halo's 1.3.0 trainer image running the ft-meta checkout, agent-browser and its browser for the
# environment actors, LoRA environmental GRPO for STEPS steps against the server job "vllm" in the same network group.
set -uo pipefail
OUT=$1
STEPS=${STEPS:-10}
DATASET=${DATASET:-/bucket/rl-test/mixed.jsonl}
GRADE=${GRADE:-whitecircle}
if [ "$GRADE" = whitecircle ] && [ -z "${WHITECIRCLE_API_KEY:-}" ]; then
    echo "GRADE=whitecircle needs the WHITECIRCLE_API_KEY job secret; submit with -s WHITECIRCLE_API_KEY or GRADE=code"
    exit 1
fi
mkdir -p "$OUT"
export HF_HOME=/tmp/hf
start=$(date +%s)
# Some hosts cap a container's tasks far below its pids.max (one stopped every rollout at about 4,770 threads), and a
# run there trains on browser errors. Starting THREAD_HEADROOM threads up front finds such a host in seconds.
THREAD_HEADROOM=${THREAD_HEADROOM:-9000}
started=$(python3 /bucket/code/rltest/thread_headroom.py "$THREAD_HEADROOM")
echo "thread headroom ${started:-0} of $THREAD_HEADROOM, nproc $(nproc), cpu.max $(cat /sys/fs/cgroup/cpu.max 2>/dev/null)" \
    | tee "$OUT/headroom.txt"
if (( ${started:-0} < THREAD_HEADROOM )); then echo "this host caps the job's threads; relaunch on another"; exit 75; fi
mkdir -p /tmp/alive && (cd /tmp/alive && python3 -m http.server 9000 > /dev/null 2>&1 &)
{
  curl -fsSL https://nodejs.org/dist/v22.23.5/node-v22.23.5-linux-x64.tar.xz | tar -xJ -C /opt
  export PATH=/opt/node-v22.23.5-linux-x64/bin:$PATH
  npm install -g agent-browser@0.45.0 2>&1 | tail -2
  agent-browser install --with-deps 2>&1 | tail -3
  agent-browser --version
} > "$OUT/setup.log" 2>&1
export PATH=/opt/node-v22.23.5-linux-x64/bin:$PATH
mkdir -p /tmp/halo && tar -xzf /bucket/code/rltest/halo.tar.gz -C /tmp/halo
cd /tmp/halo
export PYTHONPATH=/tmp/halo
RECIPE=examples/grpo/environmental/muse_glimmer/vllm/muse-glimmer-30b-browsing-lora.yaml
CKPT=/tmp/ckpt
python3 /bucket/code/rltest/make_recipe.py "$RECIPE" "$DATASET" "http://${HF_NETWORK_GROUP_PREFIX:-}vllm:8000" "$CKPT" "$GRADE" > /tmp/rl.yaml
cp /tmp/rl.yaml "$OUT/recipe.yaml"
python3 /bucket/code/rltest/verify_env.py '{"reward_terms":[{"source":"environment"}],"grade_leaks":true}' > "$OUT/verify.txt" 2>&1
grep -q verified "$OUT/verify.txt" || { echo "browser check failed"; tail -20 "$OUT/verify.txt"; exit 1; }
echo "setup done after $(( $(date +%s) - start ))s" | tee "$OUT/timing.txt"
[ "${PROBE:-0}" = 1 ] && { python3 -c "import torch, flash_attn_interface; print(torch.__version__)" 2>&1 | tail -1; nproc; df -h /dev/shm | tail -1; exit 0; }
until curl -sf "http://${HF_NETWORK_GROUP_PREFIX:-}vllm:8000/health" > /dev/null; do
    if (( $(date +%s) - start > 1800 )); then echo "server not healthy after 30 min"; exit 1; fi
    sleep 10
done
echo "server healthy after $(( $(date +%s) - start ))s" | tee -a "$OUT/timing.txt"
# Each episode runs a browser beside its Ray actor; record the container's process and thread limits and, every 20 s,
# its thread count and the commands holding the most threads.
ulimit -u unlimited 2>/dev/null || ulimit -u "$(ulimit -Hu)"
{
  echo "pids.max $(cat /sys/fs/cgroup/pids.max 2>/dev/null || cat /sys/fs/cgroup/pids/pids.max 2>/dev/null)"
  echo "ulimit -u $(ulimit -u) (hard $(ulimit -Hu))"
  echo "threads-max $(cat /proc/sys/kernel/threads-max) nproc $(nproc) OMP_NUM_THREADS ${OMP_NUM_THREADS:-unset}"
} > "$OUT/limits.txt"
(
  while true; do
    echo "$(date +%T) pids $(cat /sys/fs/cgroup/pids.current 2>/dev/null || cat /sys/fs/cgroup/pids/pids.current 2>/dev/null) threads $(ps -eLo pid= | wc -l) | $(ps -eLo comm= | sort | uniq -c | sort -rn | head -6 | tr -s ' ' | tr '\n' ';')"
    sleep 20
  done >> "$OUT/threads.txt"
) &
# The bucket mount does not keep a checkpoint save written in place (files go missing, a rewrite raises EIO), so
# checkpoints go to local disk and each finished one is copied to the bucket once, with plain writes.
# trainer_state.json is the last file a save writes.
mkdir -p /tmp/copied "$OUT/ckpt"
copy_checkpoints() {
    for dir in "$CKPT"/checkpoint-*; do
        name=$(basename "$dir")
        [ -f "$dir/trainer_state.json" ] && [ ! -e "/tmp/copied/$name" ] || continue
        cp -r "$dir" "$OUT/ckpt/" && touch "/tmp/copied/$name" && echo "copied $name after $(( $(date +%s) - start ))s" | tee -a "$OUT/timing.txt"
    done
}
( while [ ! -e /tmp/copied/stop ]; do sleep 60; copy_checkpoints; done ) &
COPIER=$!
CUDA_VISIBLE_DEVICES=0 DIST_NCCL_TIMEOUT_MINUTES=60 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    torchrun --nproc_per_node=1 scripts/training/grpo/environmental.py /tmp/rl.yaml \
    --max_steps="$STEPS" --save_steps="${SAVE_STEPS:-5}" --report_to=none 2>&1 | tee "$OUT/train.log"
echo "train exit ${PIPESTATUS[0]} after $(( $(date +%s) - start ))s" | tee -a "$OUT/timing.txt"
touch /tmp/copied/stop; wait $COPIER; copy_checkpoints
cp -r "$CKPT/completions" "$CKPT/log" "$OUT/ckpt/" 2>/dev/null
cp "$CKPT/README.md" "$OUT/ckpt/" 2>/dev/null
du -sh "$CKPT" | tee -a "$OUT/timing.txt"
# Give the mount time to upload the last copies.
sync; sleep 300
echo "trainer done" | tee -a "$OUT/timing.txt"
