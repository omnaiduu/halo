"""Shared task interface: chunking, the prompt, output parsing and chunk merging.

Every system (frontier API, untuned small model, fine-tuned small model) goes through this
one module, so a difference in scores is a difference in models, not in prompts or parsers.

Output contract per chunk: a JSON object with one key per clause type; each value is either
null (nothing in this text) or a list of passages copied verbatim from the text.
Three states are kept apart downstream (ExtractBench, arXiv:2602.12247):
    present  a list of spans        null  explicit "absent"        MISSING  key left out
and an output that is not a JSON object at all is INVALID.
"""
import json
import re

INVALID = "INVALID"
MISSING = "MISSING"

CHUNK_CHARS = 16000     # ~4k tokens of contract text per request for the small model
OVERLAP_CHARS = 3000    # longer than 99.9% of gold spans (train p99 = 1,387 chars)

SYSTEM_PROMPT = (
    "You extract clauses from commercial contracts for legal review. "
    "You copy passages exactly as written and never paraphrase or summarise."
)

_SPACE = re.compile(r"\s+")
# A model that writes the *string* "null" (or ["null"]) means "absent"; reading it as a one-word
# span would charge it with a hallucinated clause for a formatting slip.
_ABSENT_WORDS = {"null", "none", "n/a", "na", "not found", "not present"}
_FENCE = re.compile(r"^```(?:json)?\s*|\s*```$", re.I)


def squash(text):
    return _SPACE.sub(" ", text).strip()


def canonical(text):
    """Layout-canonical form: every whitespace run is one space. Returns (canon, index) where
    index[i] is the position in canon of raw character i, so gold offsets can be carried over.

    Applied at the system boundary (training and serving), it makes the pipeline invariant to
    any whitespace-only layout change by construction: two layouts of the same words give the
    same request."""
    out, index, pending_space = [], [], False
    for ch in text:
        if ch.isspace():
            pending_space = bool(out)
            index.append(len(out))
        else:
            if pending_space:
                out.append(" ")
                pending_space = False
            index.append(len(out))
            out.append(ch)
    return "".join(out), index


def chunk_spans(n_chars, chunk_chars=CHUNK_CHARS, overlap=OVERLAP_CHARS):
    """[start, end) windows covering 0..n_chars. chunk_chars=None means one window."""
    if chunk_chars is None or n_chars <= chunk_chars:
        return [(0, n_chars)]
    step = chunk_chars - overlap
    spans, start = [], 0
    while True:
        end = min(n_chars, start + chunk_chars)
        spans.append((start, end))
        if end == n_chars:
            return spans
        start += step


def build_messages(categories, text, part=None, title=None, blind=False, examples=None):
    """categories: [{"name", "description"}]. part: (index, total) when the contract is split.

    blind=True withholds the contract text and gives only the title: the memorisation probe.
    examples={name: [passages]} adds marked passages from other contracts under each clause type
    (the few-shot arm: it shows an untuned model the annotators' span convention)."""
    names = [c["name"] for c in categories]
    listing = "\n".join(f'- "{c["name"]}": {squash(c["description"])}' for c in categories)
    if examples:
        shown = "\n".join(
            f'"{name}":\n' + "\n".join(f"  - {json.dumps(squash(s), ensure_ascii=False)}" for s in examples[name])
            for name in names)
        listing += ("\n\nPassages that reviewers marked in other contracts. Match their length and "
                    f"granularity:\n{shown}")
    if blind:
        where = "a contract whose text is withheld. Only its title is given"
    elif part and part[1] > 1:
        where = f"part {part[0]} of {part[1]} of a contract"
    else:
        where = "a contract"
    body = f"Title: {title}\n[contract text withheld]" if blind else text
    user = (
        f"Below is {where}. For each clause type listed, copy every passage of the text that a "
        "lawyer should review for that clause type.\n\n"
        f"Clause types:\n{listing}\n\n"
        "Rules:\n"
        "1. Copy each passage character for character from the text. Do not reword, shorten or join passages.\n"
        "2. If the text contains nothing for a clause type, use null for it.\n"
        f"3. Return only a JSON object with exactly these keys: {json.dumps(names)}. "
        "Each value is null or a list of strings.\n\n"
        f"<contract>\n{body}\n</contract>\n\n"
        "Return the JSON object now."
    )
    return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user}]


def target_json(category_names, spans_by_category):
    """The training target / canonical output string for one chunk."""
    return json.dumps({c: (spans_by_category.get(c) or None) for c in category_names}, ensure_ascii=False)


def _is_span(value):
    return squash(value).lower().strip(".") not in _ABSENT_WORDS | {""}


def parse_output(raw, category_names):
    """Model text -> {category: [spans] | None | MISSING}, or INVALID."""
    if not isinstance(raw, str) or not raw.strip():
        return INVALID
    text = _FENCE.sub("", raw.strip())
    obj = None
    try:
        obj = json.loads(text)
    except ValueError:
        first, last = text.find("{"), text.rfind("}")
        if first != -1 and last > first:
            try:
                obj = json.loads(text[first:last + 1])
            except ValueError:
                obj = None
    if not isinstance(obj, dict):
        return INVALID
    out = {}
    for name in category_names:
        if name not in obj:
            out[name] = MISSING
            continue
        value = obj[name]
        if value is None:
            out[name] = None
        elif isinstance(value, str):
            out[name] = [value] if _is_span(value) else None
        elif isinstance(value, list):
            spans = [v for v in value if isinstance(v, str) and _is_span(v)]
            out[name] = spans or None
        else:
            return INVALID
    return out


def merge_chunks(parsed_chunks, category_names):
    """Combine per-chunk parses into one contract-level prediction.

    A span found in any chunk is kept; a category is null only if every valid chunk said null
    (or left it out). If every chunk is INVALID the whole contract is INVALID. Duplicates from
    the overlap region are dropped (same text after whitespace squashing, or contained in a
    longer kept span)."""
    valid = [p for p in parsed_chunks if p != INVALID]
    if not valid:
        return INVALID
    merged = {}
    for name in category_names:
        spans, saw_key = [], False
        for p in valid:
            value = p.get(name, MISSING)
            if value == MISSING:
                continue
            saw_key = True
            for s in value or []:
                spans.append(s)
        kept = []
        for s in sorted(spans, key=lambda x: -len(squash(x))):
            flat = squash(s)
            if not any(flat in squash(k) for k in kept):
                kept.append(s)
        if kept:
            merged[name] = kept
        else:
            merged[name] = None if saw_key else MISSING
    return merged
