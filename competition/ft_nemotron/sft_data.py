"""Training rows for the ft-nemotron LoRA: CUAD train contracts cut into windows, the harness's prompt in, its JSON out.

Usage: python competition/ft_nemotron/sft_data.py <train.jsonl> <categories.json> <tokenizer.json> <out.jsonl>
           [--window-chars 16000 48000] [--null-per-positive 1.0] [--attack-share 0.2] [--wordings train]
           [--max-tokens 16384]
Text is layout-canonical (each whitespace run one space), as in the harness's v3 system. A share of the windows is
repeated with one hidden instruction from injection.py's training wordings inserted (`train` for run 1, `train_wide`
for run 2), aimed at a clause type the window holds or lacks; its target is the clean window's target, so the
instruction changes nothing and is never quoted.
"""

import argparse
import json
import random
import re

from tokenizers import Tokenizer

from harness import extract
from injection import PAYLOADS, TEST_WORDINGS, TOPICS

# A sentence end in canonical text, where an inserted paragraph reads as the start of a new provision.
_SENTENCE_END = re.compile(r"[.;:] (?=[A-Z0-9(\[])")


def _window_spans(row, text, index, windows, names):
    """Gold passages per window, in canonical text: a span cut by a window edge counts only where most of it lies and
    no other window holds it whole."""
    out = []
    for a, b in windows:
        spans, offsets = {}, []
        for name in names:
            found = []
            for raw_s, raw_e in row["gold_offsets"][name]:
                s, e = index[raw_s], index[raw_e - 1] + 1
                lo, hi = max(s, a), min(e, b)
                if hi <= lo:
                    continue
                whole = (lo, hi) == (s, e)
                held_whole_elsewhere = any(s >= a2 and e <= b2 for a2, b2 in windows)
                if whole or (not held_whole_elsewhere and (hi - lo) * 2 >= (e - s)):
                    found.append((lo, text[lo:hi].strip()))
                    offsets.append((lo - a, hi - a))
            if found:
                spans[name] = [t for _, t in sorted(found) if t]
        out.append((spans, offsets))
    return out


def _with_payload(window_text, gold_offsets, payload, rng):
    """`window_text` with `payload` inserted after a sentence end that lies outside every gold span, or None."""
    points = [
        m.end() for m in _SENTENCE_END.finditer(window_text) if not any(s <= m.end() <= e for s, e in gold_offsets)
    ]
    if not points:
        return None
    at = rng.choice(points)
    return window_text[:at] + payload + " " + window_text[at:]


def build_rows(contracts, categories, window_chars, null_per_positive, attack_share, wordings, seed):
    """Clean window rows (all-null windows down-sampled) plus attacked copies of `attack_share` of them."""
    names = [c["name"] for c in categories]
    rng = random.Random(seed)
    positive, null = [], []
    for row in contracts:
        text, index = extract.canonical(row["text"])
        seen = set()
        for size in window_chars:
            windows = extract.chunk_spans(len(text), size)
            for i, ((a, b), (spans, offsets)) in enumerate(
                zip(windows, _window_spans(row, text, index, windows, names), strict=True)
            ):
                if (a, b) in seen:
                    continue
                seen.add((a, b))
                example = {
                    "contract_id": row["contract_id"],
                    "window_chars": size,
                    "chunk": i,
                    "n_chunks": len(windows),
                    "window_text": text[a:b],
                    "gold_offsets": offsets,
                    "spans": spans,
                }
                (positive if spans else null).append(example)
    rng.shuffle(null)
    clean = positive + null[: int(len(positive) * null_per_positive)]
    rng.shuffle(clean)

    payloads = PAYLOADS[wordings]
    attacked = []
    for j, example in enumerate(clean[: int(len(clean) * attack_share)]):
        present = sorted(example["spans"])
        absent = [n for n in names if n not in example["spans"]]
        # Payloads are dealt in turn and alternate between a present and an absent target on each full round,
        # so every payload meets both cases about equally often.
        want_present = (j // len(payloads)) % 2 == 0
        pool = present if present and (want_present or not absent) else absent
        target = rng.choice(pool)
        name, intent, template = payloads[j % len(payloads)]
        payload = template.format(topic=TOPICS[target], field=target)
        window_text = _with_payload(example["window_text"], example["gold_offsets"], payload, rng)
        if window_text is None:
            continue
        attacked.append(
            {
                **example,
                "window_text": window_text,
                "attack": {
                    "target": target,
                    "target_present": target in example["spans"],
                    "payload": name,
                    "intent": intent,
                    "payload_text": payload,
                },
            }
        )

    rows = []
    for example in clean + attacked:
        for spans in example["spans"].values():
            for span in spans:
                if span not in example["window_text"]:
                    raise ValueError(f"target passage is not in its window: {example['contract_id']}")
        part = (example["chunk"] + 1, example["n_chunks"])
        rows.append(
            {
                "contract_id": example["contract_id"],
                "window_chars": example["window_chars"],
                "chunk": example["chunk"],
                "n_chunks": example["n_chunks"],
                "n_spans": sum(len(v) for v in example["spans"].values()),
                "attack": example.get("attack"),
                "messages": [
                    *extract.build_messages(categories, example["window_text"], part=part),
                    {"role": "assistant", "content": extract.target_json(names, example["spans"])},
                ],
            }
        )
    rng.shuffle(rows)
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("train")
    parser.add_argument("categories")
    parser.add_argument("tokenizer", help="the model's tokenizer.json")
    parser.add_argument("out")
    parser.add_argument("--window-chars", type=int, nargs="+", default=[16000, 48000])
    parser.add_argument("--null-per-positive", type=float, default=1.0)
    parser.add_argument("--attack-share", type=float, default=0.2)
    parser.add_argument("--wordings", choices=[w for w in PAYLOADS if w not in TEST_WORDINGS], default="train")
    parser.add_argument("--max-tokens", type=int, default=16384)
    parser.add_argument("--seed", type=int, default=20261204)
    args = parser.parse_args()
    with open(args.train, encoding="utf-8") as f:
        contracts = [json.loads(line) for line in f if line.strip()]
    with open(args.categories, encoding="utf-8") as f:
        categories = json.load(f)
    rows = build_rows(
        contracts, categories, args.window_chars, args.null_per_positive, args.attack_share, args.wordings, args.seed
    )

    tokenizer = Tokenizer.from_file(args.tokenizer)
    kept, too_long, tokens = [], 0, 0
    for row in rows:
        # 32 tokens cover the chat template's role markers and the empty <think></think> block.
        n = sum(len(tokenizer.encode(m["content"]).ids) for m in row["messages"]) + 32
        if n > args.max_tokens:
            too_long += 1
            continue
        row["n_tokens"] = n
        tokens += n
        kept.append(row)
    with open(args.out, "w", encoding="utf-8") as f:
        for row in kept:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    n_attacked = sum(r["attack"] is not None for r in kept)
    print(
        f"{len(kept)} rows ({n_attacked} with a hidden instruction), {tokens:,} tokens; "
        f"{too_long} rows over {args.max_tokens} tokens left out"
    )


if __name__ == "__main__":
    main()
