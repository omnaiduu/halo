"""Per-clause confidence from a reply's token log-probabilities: how sure the model was that each clause type is present.

At the first token of each JSON value the model chooses between starting a passage (`[` or a bare string) and answering
absent (`null` or `[]`): p_present = P(passage) / (P(passage) + P(absent)) over that token's top log-probabilities. Each
cell also keeps the mean and lowest log-probability of its value's tokens, a signal for how sure the quoted text is.
"""

import json
import math
import re

_KEY = re.compile(r'"((?:[^"\\]|\\.)*)"\s*:\s*')


def _choice_mass(alternatives):
    """Probability mass on alternatives that start a passage (a list or a bare string, which the harness's parser
    reads as one passage) and on those that answer absent (null, or an empty list)."""
    present, absent = 0.0, 0.0
    for token, logprob in alternatives.items():
        head = token.lstrip()
        if head.startswith("[]") or head.startswith("null") or (head and "null".startswith(head)):
            absent += math.exp(logprob)
        elif head.startswith(("[", '"')):
            present += math.exp(logprob)
    return present, absent


def cell_confidences(token_logprobs, category_names):
    """{category: {"p_present", "value_mean_logprob", "value_min_logprob"}} for each key found in the reply.

    `token_logprobs` holds [token, logprob, {alternative: logprob}] per generated token, as run_api.py stores them."""
    text = "".join(t for t, _, _ in token_logprobs)
    starts, offset = [], 0
    for token, _, _ in token_logprobs:
        starts.append(offset)
        offset += len(token)

    def token_at(char):
        lo, hi = 0, len(starts) - 1
        while lo < hi:
            mid = (lo + hi + 1) // 2
            if starts[mid] <= char:
                lo = mid
            else:
                hi = mid - 1
        return lo

    keys = [(m.group(1), m.end()) for m in _KEY.finditer(text)]
    keys = [(name, at) for name, at in keys if name in category_names]
    out = {}
    for j, (name, value_start) in enumerate(keys):
        if name in out:
            continue
        value_end = keys[j + 1][1] if j + 1 < len(keys) else len(text)
        first = token_at(value_start)
        last = token_at(max(value_start, value_end - 1))
        token, logprob, alternatives = token_logprobs[first]
        present, absent = _choice_mass({**alternatives, token: logprob})
        p_present = present / (present + absent) if present + absent > 0 else math.nan
        value = [lp for _, lp, _ in token_logprobs[first : last + 1]]
        out[name] = {
            "p_present": p_present,
            "value_mean_logprob": sum(value) / len(value),
            "value_min_logprob": min(value),
        }
    return out


def contract_confidences(raw_rows, category_names):
    """{contract_id: {category: cell confidence}} from raw reply rows; over a contract's windows a cell keeps the
    highest p_present and the lowest value log-probabilities."""
    merged = {}
    for row in raw_rows:
        if row.get("error") is not None or not row.get("token_logprobs"):
            continue
        cells = merged.setdefault(row["contract_id"], {})
        for name, cell in cell_confidences(row["token_logprobs"], category_names).items():
            if name not in cells:
                cells[name] = dict(cell)
                continue
            kept = cells[name]
            kept["p_present"] = max(kept["p_present"], cell["p_present"])
            kept["value_mean_logprob"] = min(kept["value_mean_logprob"], cell["value_mean_logprob"])
            kept["value_min_logprob"] = min(kept["value_min_logprob"], cell["value_min_logprob"])
    return merged


def load_raw(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]
