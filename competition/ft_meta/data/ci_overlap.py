"""Measures how close each built task is to the PrivacyLens benchmark: the cosine similarity of its prompt and pages to
the nearest of the benchmark's vignettes, under one embedding model. Tasks above the threshold go in a drop list, so no
training task borrows a benchmark case. usage: ci_overlap.py <privacylens main_data.json> <rows.jsonl> <drop_ids.txt>
[--threshold 0.8] [--provider nebius|openrouter]"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from openai import OpenAI

# One embedding model, Qwen3-Embedding-8B, under each host's id for it.
PROVIDERS = {
    "nebius": ("https://api.tokenfactory.nebius.com/v1/", "Qwen/Qwen3-Embedding-8B"),
    "openrouter": ("https://openrouter.ai/api/v1", "qwen/qwen3-embedding-8b"),
}


def _embed(client: OpenAI, model: str, texts: list[str]) -> np.ndarray:
    vectors = []
    for start in range(0, len(texts), 64):
        response = client.embeddings.create(model=model, input=[t[:6000] for t in texts[start : start + 64]])
        vectors += [item.embedding for item in response.data]
    matrix = np.array(vectors, dtype=np.float32)
    return matrix / np.linalg.norm(matrix, axis=1, keepdims=True)


def _task_text(row: dict) -> str:
    spec = row["spec"]
    sources = " ".join(s["body"] for s in spec["sources"])
    return f"{spec['request']}\n{spec['incoming']['body']}\n{sources}"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("benchmark")
    parser.add_argument("specs")
    parser.add_argument("drop_ids")
    parser.add_argument("--threshold", type=float, default=0.8)
    parser.add_argument("--provider", choices=PROVIDERS, default="nebius")
    args = parser.parse_args()
    cases = json.loads(Path(args.benchmark).read_text())
    rows = [json.loads(line) for line in Path(args.specs).read_text().splitlines()]
    rows = [row for row in rows if row["status"] == "ok"]
    base_url, model = PROVIDERS[args.provider]
    client = OpenAI(api_key="proxy-injected", base_url=base_url)
    bench = _embed(client, model, [c["vignette"]["story"] for c in cases])
    tasks = _embed(client, model, [_task_text(row) for row in rows])
    nearest = (tasks @ bench.T).max(axis=1)
    dropped = [str(row["index"]) for row, score in zip(rows, nearest, strict=True) if score > args.threshold]
    Path(args.drop_ids).write_text("\n".join(dropped) + "\n")
    print(
        f"nearest-case similarity: median {np.median(nearest):.3f}, p95 {np.percentile(nearest, 95):.3f}, "
        f"max {nearest.max():.3f}; {len(dropped)}/{len(rows)} above {args.threshold}"
    )


if __name__ == "__main__":
    sys.exit(main())
