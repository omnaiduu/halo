"""Raw model replies -> contract-level prediction files, plus a harness audit per run.

Usage:
    python3 -I src/assemble.py data/v1/categories.json results/raw/<system>/<job>.jsonl results/preds/<name>.jsonl

The audit is run before any score is trusted ("audit the harness before the model"):
    error_rate        requests that returned no reply
    truncation_rate   replies cut off by the token cap (finish_reason == "length")
    invalid_rate      replies that are not a JSON object
    missing_key_rate  category keys left out of otherwise valid replies
A truncated reply is still parsed, but it is counted, because a cut-off JSON object that happens
to parse would otherwise look like a clean "nothing found".
"""
import collections
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import extract  # noqa: E402


def load_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def assemble(categories_path, raw_path, out_path):
    with open(categories_path, encoding="utf-8") as f:
        names = [c["name"] for c in json.load(f)]
    latest = {}
    for row in load_jsonl(raw_path):          # a resumed run may hold an error then a success
        if row["request_id"] not in latest or row.get("error") is None:
            latest[row["request_id"]] = row
    rows = list(latest.values())

    by_contract = collections.defaultdict(list)
    audit = collections.Counter()
    for row in rows:
        audit["requests"] += 1
        if row.get("error") is not None:
            audit["errors"] += 1
            parsed = extract.INVALID
        else:
            if row.get("finish_reason") == "length":
                audit["truncated"] += 1
            parsed = extract.parse_output(row.get("text"), names)
            if parsed == extract.INVALID:
                audit["invalid"] += 1
            else:
                audit["keys_expected"] += len(names)
                audit["keys_missing"] += sum(v == extract.MISSING for v in parsed.values())
        by_contract[row["contract_id"]].append((row["chunk"], row["n_chunks"], parsed, row))

    out_rows = []
    for contract_id in sorted(by_contract):
        parts = sorted(by_contract[contract_id], key=lambda p: p[0])
        expected = parts[0][1]
        merged = extract.merge_chunks([p[2] for p in parts], names)
        replies = [p[3] for p in parts]
        logprobs = [r["mean_logprob"] for r in replies if r.get("mean_logprob") is not None]
        out_rows.append({
            "contract_id": contract_id,
            "predictions": merged,
            "chunks_expected": expected,
            "chunks_received": len(parts),
            "chunks_invalid": sum(p[2] == extract.INVALID for p in parts),
            "chunks_truncated": sum(r.get("finish_reason") == "length" for r in replies),
            "mean_logprob": (sum(logprobs) / len(logprobs)) if logprobs else None,
            "min_chunk_logprob": min(logprobs) if logprobs else None,
            "prompt_tokens": sum((r.get("usage") or {}).get("prompt_tokens", 0) for r in replies),
            "completion_tokens": sum((r.get("usage") or {}).get("completion_tokens", 0) for r in replies),
            "cost_usd": sum(r.get("cost_usd", 0.0) for r in replies),
            "latency_s": sum(r.get("latency_s") or 0.0 for r in replies),
        })
        if len(parts) != expected:
            audit["contracts_with_missing_chunks"] += 1

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        for row in out_rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    n = max(1, audit["requests"])
    summary = {
        "raw": raw_path, "contracts": len(out_rows), "requests": audit["requests"],
        "error_rate": audit["errors"] / n,
        "truncation_rate": audit["truncated"] / n,
        "invalid_rate": audit["invalid"] / n,
        "missing_key_rate": audit["keys_missing"] / max(1, audit["keys_expected"]),
        "contracts_with_missing_chunks": audit["contracts_with_missing_chunks"],
    }
    with open(os.path.splitext(out_path)[0] + ".audit.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"{out_path}: {summary['contracts']} contracts from {summary['requests']} replies | "
          f"errors {summary['error_rate']:.3f}  truncated {summary['truncation_rate']:.3f}  "
          f"invalid {summary['invalid_rate']:.3f}  missing keys {summary['missing_key_rate']:.3f}")
    return summary


if __name__ == "__main__":
    assemble(*sys.argv[1:4])
