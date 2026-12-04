"""Scoring for contract clause extraction.

Matching rule follows CUAD (Hendrycks et al. 2021, arXiv:2103.06268): lowercase, remove
punctuation, split on whitespace, and count a predicted span as matching a gold span when
the Jaccard similarity of the two word sets is >= 0.5. Per (contract, category) cell, a
gold span with any matching prediction is a true positive, otherwise a false negative;
a prediction matching no gold span is a false positive. Precision = TP / (TP + FP) as in
CUAD's own evaluation.

Every cell also gets failure codes (one decision path, no judgement calls):
    F0 invalid output            the prediction could not be parsed
    F1 omission                  gold present, prediction null or missing
    F2 hallucinated clause       gold absent, prediction present
    F3 wrong location            an unmatched gold span with zero overlap
    F4 boundary                  an unmatched gold span with 0 < Jaccard < 0.5
    F6 not verbatim              a predicted span that does not occur in the contract
(F5 normalisation and F7 retrieval miss are added once typed fields and chunking exist.)
"""
import math
import re

THRESHOLD = 0.5
INVALID = "INVALID"   # output could not be parsed
MISSING = "MISSING"   # category key absent from the output

_PUNCT = re.compile(r"[^\w\s]")
_SPACE = re.compile(r"\s+")


def word_set(text):
    return set(_PUNCT.sub("", text.lower()).split())


def jaccard(a, b):
    union = a | b
    return len(a & b) / len(union) if union else 0.0


def squash(text):
    return _SPACE.sub(" ", text).strip()


def score_cell(gold_spans, pred, contract_text, substring_rule=False):
    """Score one (contract, category). `pred` is a list of spans, None, MISSING or INVALID."""
    cell = {"gold_present": bool(gold_spans), "n_gold": len(gold_spans), "tp": 0, "fn": 0,
            "fp": 0, "n_pred": 0, "not_verbatim": 0, "best_j": [], "codes": []}

    if pred == INVALID:
        cell.update(state="invalid", fn=len(gold_spans), best_j=[0.0] * len(gold_spans))
        cell["codes"].append("F0")
        return cell

    spans = [] if pred in (None, MISSING) else [p for p in pred if p and p.strip()]
    if not spans:
        cell.update(state="missing" if pred == MISSING else "null",
                    fn=len(gold_spans), best_j=[0.0] * len(gold_spans))
        if gold_spans:
            cell["codes"].append("F1")
        return cell

    cell.update(state="present", n_pred=len(spans))
    flat_text = squash(contract_text)
    cell["not_verbatim"] = sum(squash(p) not in flat_text for p in spans)
    if cell["not_verbatim"]:
        cell["codes"].append("F6")

    pred_sets = [word_set(p) for p in spans]
    pred_matched = [False] * len(spans)
    for gold in gold_spans:
        gold_set = word_set(gold)
        scores = [jaccard(gold_set, ps) for ps in pred_sets]
        cell["best_j"].append(max(scores))
        hit = False
        for i, (p, s) in enumerate(zip(spans, scores)):
            if s >= THRESHOLD or (substring_rule and squash(gold).lower() in squash(p).lower()):
                hit = True
                pred_matched[i] = True
        if hit:
            cell["tp"] += 1
        else:
            cell["fn"] += 1
            cell["codes"].append("F3" if max(scores) == 0.0 else "F4")
    cell["fp"] = pred_matched.count(False)
    if not gold_spans:
        cell["codes"].append("F2")
    return cell


def _ratio(num, den):
    return num / den if den else math.nan


def category_metrics(cells):
    """Aggregate the cells of one category (one cell per contract)."""
    tp = sum(c["tp"] for c in cells)
    fp = sum(c["fp"] for c in cells)
    fn = sum(c["fn"] for c in cells)
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    gold_absent = [c for c in cells if not c["gold_present"]]
    gold_present = [c for c in cells if c["gold_present"]]
    n_pred = sum(c["n_pred"] for c in cells)
    best_j = [j for c in cells for j in c["best_j"]]
    return {
        "precision": p,
        "recall": r,
        "f1": 2 * p * r / (p + r) if p + r else 0.0,
        "f2": 5 * p * r / (4 * p + r) if 4 * p + r else 0.0,
        "no_answer_fpr": _ratio(sum(c["state"] == "present" for c in gold_absent), len(gold_absent)),
        "false_null_rate": _ratio(sum(c["state"] in ("null", "missing") for c in gold_present), len(gold_present)),
        "invalid_rate": _ratio(sum(c["state"] == "invalid" for c in cells), len(cells)),
        "verbatim_rate": _ratio(n_pred - sum(c["not_verbatim"] for c in cells), n_pred),
        "mean_best_jaccard": _ratio(sum(best_j), len(best_j)),
        "support_pos": len(gold_present),
        "support_neg": len(gold_absent),
    }


def macro(per_category, key):
    vals = [m[key] for m in per_category.values() if not math.isnan(m[key])]
    return sum(vals) / len(vals) if vals else math.nan
