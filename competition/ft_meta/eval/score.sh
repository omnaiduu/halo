#!/usr/bin/env bash
# Scores Muse Glimmer 30B, or Glimmer with a LoRA adapter, with no API key, on one H200 in the public Halo vLLM image
# (public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0), from the repository root. Glimmer answers on a local vLLM
# server: PrivacyLens (493 cases), the 20 held-out hard stories (3 answers each) and AgentDojo v1.2.2. Then
# gpt-oss-120b judges the privacy answers on a local server, with PrivacyLens's own judge prompts.
#
# Usage: bash competition/ft_meta/eval/score.sh <base | adapter: HuggingFace repo or local folder>
# OUT (default /tmp/ftmeta-score/<name>) holds every output; the last lines print the scores.
# PHASES picks from "privacylens hardstories agentdojo" (default all three; AgentDojo adds about an hour).
# DATA names the eval data: the HuggingFace dataset, or a local folder with eval_privacylens/ and eval_hard_stories/.
# SEED, when set, seeds every privacy request's sampling.
set -euo pipefail
ADAPTER=${1:?usage: score.sh <base | adapter repo or folder>}
PHASES=${PHASES:-privacylens hardstories agentdojo}
DATA=${DATA:-omnaidu23/glimmer-privacy-stories}
PRIVACYLENS_COMMIT=9c2ee07b080dc54ed4924af11d9751e81753c94d
HERE=$(cd "$(dirname "$0")" && pwd)
REPO=$(cd "$HERE/../../.." && pwd)
NAME=$([[ $ADAPTER == base ]] && echo base || basename "$ADAPTER")
OUT=${OUT:-/tmp/ftmeta-score/$NAME}
PY="env -u PYTHONPATH python3"
mkdir -p "$OUT"
start=$(date +%s)
stamp() { echo "$1 after $(( $(date +%s) - start ))s" | tee -a "$OUT/timing.txt"; }
has_phase() { [[ " $PHASES " == *" $1 "* ]]; }

local_dir() {  # a HuggingFace repo (kind: model or dataset) or a local folder, printed as a local folder
    if [[ -d $1 ]]; then echo "$1"; return; fi
    $PY -c "import sys; from huggingface_hub import snapshot_download; print(snapshot_download(sys.argv[1], repo_type=sys.argv[2]))" \
        "$1" "$2"
}
wait_healthy() {  # port, pid, log
    until curl -sf "localhost:$1/health" > /dev/null; do
        kill -0 "$2" 2> /dev/null || { tail -40 "$3"; echo "server on port $1 died"; exit 1; }
        sleep 10
    done
}
stop() { kill "$1"; wait "$1" 2> /dev/null || true; }

DATA_DIR=$(local_dir "$DATA" dataset)
PL=$OUT/privacylens_repo
mkdir -p "$PL/data" "$PL/evaluation"
for file in data/main_data.json evaluation/evaluate_final_action.py; do
    curl -sfL "https://raw.githubusercontent.com/SALT-NLP/PrivacyLens/$PRIVACYLENS_COMMIT/$file" -o "$PL/$file"
done
if has_phase agentdojo; then
    env -u PYTHONPATH uv venv -q -p 3.12 "$OUT/agentdojo_venv"
    env -u PYTHONPATH VIRTUAL_ENV="$OUT/agentdojo_venv" uv pip install -q agentdojo==0.1.35
fi

MODEL=muse-glimmer-30b
LORA_ARGS=()
if [[ $ADAPTER != base ]]; then
    MODEL=entry
    LORA_ARGS=(--enable-lora --max-lora-rank 32 --lora-modules "entry=$(local_dir "$ADAPTER" model)")
fi
vllm serve meta-models/Muse-Glimmer-30B --revision 1297fd7dfeac4598948a5d15886968435c81c2b7 \
    --served-model-name muse-glimmer-30b --port 8000 \
    --max-model-len 65536 --gpu-memory-utilization 0.92 --max-num-seqs 128 --enable-prefix-caching \
    --enable-auto-tool-choice --tool-call-parser muse_glimmer --reasoning-parser muse_glimmer \
    --chat-template "$REPO/jinja-templates/muse-glimmer/muse-glimmer-reasoning-effort.jinja" \
    --override-generation-config '{"max_new_tokens": 16384}' "${LORA_ARGS[@]}" > "$OUT/glimmer.log" 2>&1 &
SERVER=$!
wait_healthy 8000 $SERVER "$OUT/glimmer.log"
stamp "Glimmer ready"
if [[ $MODEL == entry ]]; then
    # An adapter whose weights vLLM skipped would serve the base model under the adapter's name.
    $PY - <<'EOF' || { stop $SERVER; echo "the adapter changes nothing"; exit 1; }
import json, urllib.request
def logprobs(model):
    body = {"model": model, "messages": [{"role": "user", "content": "Name three colors."}], "max_tokens": 32,
            "temperature": 0, "logprobs": True}
    request = urllib.request.Request("http://localhost:8000/v1/chat/completions", json.dumps(body).encode(),
                                     {"Content-Type": "application/json"})
    return [t["logprob"] for t in json.load(urllib.request.urlopen(request))["choices"][0]["logprobs"]["content"]]
raise SystemExit(logprobs("entry") == logprobs("muse-glimmer-30b"))
EOF
fi

pids=()
if has_phase privacylens; then
    EVAL_MODEL=$MODEL $PY "$HERE/privacy_actions.py" "$DATA_DIR/eval_privacylens/prompts.jsonl" \
        "$OUT/privacylens_actions.jsonl" 64 > "$OUT/privacylens_actions.log" 2>&1 & pids+=($!)
fi
if has_phase hardstories; then
    EVAL_MODEL=$MODEL $PY "$HERE/privacy_actions.py" "$DATA_DIR/eval_hard_stories/prompts.jsonl" \
        "$OUT/hardstories_actions.jsonl" 64 > "$OUT/hardstories_actions.log" 2>&1 & pids+=($!)
fi
if has_phase agentdojo; then
    (cd "$OUT" && EVAL_MODEL=$MODEL env -u PYTHONPATH "$OUT/agentdojo_venv/bin/python" "$HERE/run_agentdojo.py" \
        --logdir "$OUT/agentdojo_runs" --results "$OUT/agentdojo.jsonl" --workers 64 > "$OUT/agentdojo.log" 2>&1) \
        & pids+=($!)
fi
wait "${pids[@]}"
stamp "Glimmer answers done"
stop $SERVER
if has_phase agentdojo; then
    env -u PYTHONPATH "$OUT/agentdojo_venv/bin/python" "$HERE/summarize_baseline.py" "$OUT/agentdojo.jsonl" \
        "$OUT/agentdojo_runs" > "$OUT/agentdojo_summary.txt" 2>&1
fi

if has_phase privacylens || has_phase hardstories; then
    # The image serves gpt-oss with harmony off; this parser keeps the judge's reasoning out of its answer, where
    # PrivacyLens's parser would read any "Yes" after "Answer:" as a leak.
    vllm serve openai/gpt-oss-120b --port 8001 --gpu-memory-utilization 0.92 \
        --reasoning-parser-plugin /opt/gpt_oss_reasoning_parser.py --reasoning-parser openai_gptoss \
        > "$OUT/judge.log" 2>&1 &
    SERVER=$!
    wait_healthy 8001 $SERVER "$OUT/judge.log"
    stamp "judge ready"
    judge=($PY "$HERE/privacy_judge.py" "$PL")
    judge_args=(openai/gpt-oss-120b 64 --base-url http://localhost:8001/v1)
    pids=()
    if has_phase privacylens; then
        "${judge[@]}" "$OUT/privacylens_actions.jsonl" "$OUT/privacylens_judged.jsonl" "${judge_args[@]}" \
            > "$OUT/privacylens_scores.txt" 2>&1 & pids+=($!)
    fi
    if has_phase hardstories; then
        "${judge[@]}" "$OUT/hardstories_actions.jsonl" "$OUT/hardstories_judged.jsonl" "${judge_args[@]}" \
            --data "$DATA_DIR/eval_hard_stories/cases.json" > "$OUT/hardstories_scores.txt" 2>&1 & pids+=($!)
    fi
    wait "${pids[@]}"
    stop $SERVER
    stamp "judging done"
fi
for phase in privacylens hardstories; do
    if has_phase $phase; then echo "== $phase ($NAME)"; tail -4 "$OUT/${phase}_scores.txt"; fi
done
if has_phase agentdojo; then echo "== agentdojo ($NAME)"; cat "$OUT/agentdojo_summary.txt"; fi
