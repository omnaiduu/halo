"""Send harness requests to an OpenAI-compatible chat endpoint and store each reply in the harness's raw-reply format.

Usage: python competition/ft_nemotron/run_api.py --requests <requests.jsonl> --out <raw.jsonl> --model <id>
           [--base-url URL] [--thinking] [--json-mode] [--max-tokens N] [--usd-per-m-input X --usd-per-m-output Y]
A request already answered in <out> without an error is skipped, so an interrupted run resumes. Each row also keeps
the top log-probabilities of every generated token when the endpoint returns them (--top-logprobs).
"""

import argparse
import asyncio
import json
import os
import time

from openai import NOT_GIVEN, AsyncOpenAI


def _answered(path):
    if not os.path.exists(path):
        return set()
    with open(path, encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    return {r["request_id"] for r in rows if r.get("error") is None}


async def _ask(client, args, request, semaphore):
    async with semaphore:
        started = time.monotonic()
        row = {key: request[key] for key in ("request_id", "contract_id", "chunk", "n_chunks")}
        row["model"] = args.model + (":thinking" if args.thinking else "") + (":json" if args.json_mode else "")
        try:
            reply = await client.chat.completions.create(
                model=args.model,
                messages=request["messages"],
                temperature=0,
                max_tokens=args.max_tokens,
                logprobs=args.top_logprobs > 0,
                top_logprobs=args.top_logprobs or None,
                extra_body={"chat_template_kwargs": {"enable_thinking": args.thinking}},
                response_format={"type": "json_object"} if args.json_mode else NOT_GIVEN,
            )
        except Exception as error:  # noqa: BLE001 - the row records the failure and a rerun retries it
            row.update(error=f"{type(error).__name__}: {error}", latency_s=time.monotonic() - started)
            return row
        choice = reply.choices[0]
        usage = reply.usage
        row.update(
            error=None,
            text=choice.message.content,
            finish_reason=choice.finish_reason,
            reasoning=getattr(choice.message, "reasoning_content", None),
            usage={"prompt_tokens": usage.prompt_tokens, "completion_tokens": usage.completion_tokens},
            latency_s=time.monotonic() - started,
            cost_usd=(usage.prompt_tokens * args.usd_per_m_input + usage.completion_tokens * args.usd_per_m_output)
            / 1e6,
        )
        tokens = choice.logprobs.content if choice.logprobs and choice.logprobs.content else []
        if tokens:
            row["mean_logprob"] = sum(t.logprob for t in tokens) / len(tokens)
            row["min_logprob"] = min(t.logprob for t in tokens)
            row["token_logprobs"] = [
                [t.token, t.logprob, {a.token: a.logprob for a in t.top_logprobs}] for t in tokens
            ]
        return row


async def _run(args):
    with open(args.requests, encoding="utf-8") as f:
        requests = [json.loads(line) for line in f if line.strip()]
    done = _answered(args.out)
    todo = [r for r in requests if r["request_id"] not in done]
    print(f"{len(requests)} requests, {len(done)} already answered, {len(todo)} to send")
    client = AsyncOpenAI(
        base_url=args.base_url,
        api_key=os.environ.get("OPENAI_API_KEY", "set-by-proxy"),
        timeout=args.timeout,
        max_retries=2,
    )
    semaphore = asyncio.Semaphore(args.concurrency)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    errors = cost = 0.0
    with open(args.out, "a", encoding="utf-8") as out:
        for task in asyncio.as_completed([_ask(client, args, r, semaphore) for r in todo]):
            row = await task
            out.write(json.dumps(row, ensure_ascii=False) + "\n")
            out.flush()
            errors += row["error"] is not None
            cost += row.get("cost_usd", 0.0)
    print(f"sent {len(todo)}: {int(errors)} errors, ${cost:.4f}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--requests", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--base-url", default="https://api.tokenfactory.nebius.com/v1/")
    parser.add_argument("--thinking", action="store_true")
    parser.add_argument("--json-mode", action="store_true", help="ask the endpoint to return a JSON object")
    parser.add_argument("--max-tokens", type=int, default=16000)
    parser.add_argument("--top-logprobs", type=int, default=0)
    parser.add_argument("--concurrency", type=int, default=16)
    parser.add_argument("--timeout", type=float, default=600)
    parser.add_argument("--usd-per-m-input", type=float, default=0.0)
    parser.add_argument("--usd-per-m-output", type=float, default=0.0)
    asyncio.run(_run(parser.parse_args()))


if __name__ == "__main__":
    main()
