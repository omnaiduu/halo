"""Turn contract rows into chat requests with the harness's prompt, one per contract or one per window.

Usage: python competition/ft_nemotron/prompts.py <rows.jsonl> <categories.json> <out.jsonl> [--chunk-chars N] [--canonical]
A row that carries "attack_id" (from injection.py) keeps it as the request's id prefix, so replies stay keyed per attack.
--canonical squashes every whitespace run to one space before the prompt is built, as the harness's v3 system does.
"""

import argparse
import json

from harness import extract


def build_requests(rows, categories, chunk_chars=None, canonical=False):
    """One request per window of each row's text; chunk_chars=None sends each contract whole."""
    out = []
    for row in rows:
        key = row.get("attack_id", row["contract_id"])
        text = extract.canonical(row["text"])[0] if canonical else row["text"]
        windows = extract.chunk_spans(len(text), chunk_chars)
        for i, (start, end) in enumerate(windows):
            out.append(
                {
                    "request_id": f"{key}#{i}",
                    "contract_id": key,
                    "chunk": i,
                    "n_chunks": len(windows),
                    "messages": extract.build_messages(categories, text[start:end], part=(i + 1, len(windows))),
                }
            )
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("rows")
    parser.add_argument("categories", help="categories.json written by cuad.py")
    parser.add_argument("out")
    parser.add_argument("--chunk-chars", type=int, default=None)
    parser.add_argument("--canonical", action="store_true")
    args = parser.parse_args()
    with open(args.rows, encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    with open(args.categories, encoding="utf-8") as f:
        categories = json.load(f)
    requests = build_requests(rows, categories, args.chunk_chars, args.canonical)
    with open(args.out, "w", encoding="utf-8") as f:
        for request in requests:
            f.write(json.dumps(request, ensure_ascii=False) + "\n")
    print(f"{len(requests)} requests from {len(rows)} rows")


if __name__ == "__main__":
    main()
