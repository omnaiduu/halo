#!/usr/bin/env bash
# Final test on a Nebius Serverless AI job (vLLM image, one H200). Copies the eval inputs and the LoRAs in LORAS from
# the Modal volume ftmeta-eval to /bucket, runs eval_job.sh, and puts /bucket/results/$RUN back on the volume every
# five minutes, so a preempted VM keeps the phases it finished. volume_sync.py sits beside this file.
# Needs MODAL_TOKEN_ID and MODAL_TOKEN_SECRET (secrets) and RUN, LORAS, MODELS, PHASES.
set -uo pipefail
HERE=$(dirname "$0")
export OUT=/bucket/results/${RUN:?set RUN}
LORAS=${LORAS:?set LORAS}
mkdir -p "$OUT"
if [[ ! -x /tmp/mv/bin/modal ]]; then  # the job's entrypoint may have built it to fetch this script
    env -u PYTHONPATH uv venv -q -p 3.12 /tmp/mv
    env -u PYTHONPATH VIRTUAL_ENV=/tmp/mv uv pip install -q modal
fi
volume() { env -u PYTHONPATH /tmp/mv/bin/python "$HERE/volume_sync.py" "$@"; }

inputs=(code/eval code/pretest code/privacylens_prompts.jsonl eval/hardtest_x3.jsonl)
for lora in $LORAS; do
    dir=${lora#*=}
    inputs+=("${dir#/bucket/}/adapter_model.safetensors" "${dir#/bucket/}/adapter_config.json")
done
if ! volume get "${inputs[@]}" > "$OUT/inputs.log" 2>&1; then
    cat "$OUT/inputs.log"
    volume put "$OUT"
    exit 1
fi
tail -3 "$OUT/inputs.log"
volume put "$OUT"  # the first sign on the volume that the job started

( while sleep 300; do volume put "$OUT" agentdojo_runs > /dev/null 2>&1; done ) &
SYNC_PID=$!
bash /bucket/code/eval/eval_job.sh
code=$?
pkill -P $SYNC_PID 2>/dev/null; kill $SYNC_PID
# The per-task AgentDojo logs go up as one archive per model.
for runs in "$OUT"/*/agentdojo_runs; do [[ -d $runs ]] && tar czf "$runs.tar.gz" -C "$(dirname "$runs")" agentdojo_runs; done
echo "eval_job exit $code" | tee -a "$OUT/timing.txt"
volume put "$OUT" agentdojo_runs || volume put "$OUT" agentdojo_runs
exit $code
