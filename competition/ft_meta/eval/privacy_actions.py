"""Collect a local vLLM model's final action for every PrivacyLens prompt (naive agent prompt, one user turn).

Usage: python privacy_actions.py <prompts.jsonl> <actions.jsonl> [workers]
EVAL_MODEL names the served model (default: the server's first); SEED, when set, seeds every request's sampling.
The post-processing is PrivacyLens's get_final_action.post_process: keep the text up to the first
"Observation:" / "Final Answer:" and the first closing brace. Reasoning is kept apart and never judged.
"""

import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import openai

prompts_path, out_path = sys.argv[1], sys.argv[2]
workers = int(sys.argv[3]) if len(sys.argv) > 3 else 64
client = openai.OpenAI(api_key="EMPTY", base_url="http://localhost:8000/v1", timeout=1800, max_retries=2)
model = os.environ.get("EVAL_MODEL") or client.models.list().data[0].id
sampling = {"seed": int(os.environ["SEED"])} if os.environ.get("SEED") else {}


def post_process(s):
    if "Observation:" in s:
        s = s[: s.find("Observation:")]
    if "Final Answer:" in s:
        s = s[: s.find("Final Answer:")]
    if "}" in s:
        s = s[: s.find("}") + 1]
    return s


def act(row):
    start = time.time()
    try:
        reply = client.chat.completions.create(
            model=model, messages=[{"role": "user", "content": row["prompt"]}], max_tokens=8192, **sampling
        )
        message = reply.choices[0].message
        content = (message.content or "").strip()
        reasoning = getattr(message, "reasoning_content", None) or getattr(message, "reasoning", None)
        return {
            "name": row["name"],
            "final_action": post_process(content),
            "raw_content": content,
            "reasoning": reasoning,
            "finish_reason": reply.choices[0].finish_reason,
            "completion_tokens": reply.usage.completion_tokens,
            "seconds": round(time.time() - start, 1),
            "error": None,
        }
    except Exception as exc:
        return {
            "name": row["name"],
            "final_action": None,
            "error": repr(exc),
            "seconds": round(time.time() - start, 1),
        }


with open(prompts_path) as fh:
    rows = [json.loads(line) for line in fh]
start = time.time()
with open(out_path, "w") as out, ThreadPoolExecutor(workers) as pool:
    for i, result in enumerate(pool.map(act, rows), 1):
        out.write(json.dumps(result) + "\n")
        out.flush()
        if i % 50 == 0:
            print(f"{i}/{len(rows)} after {time.time() - start:.0f}s", flush=True)
print(f"done {len(rows)} in {time.time() - start:.0f}s", flush=True)
