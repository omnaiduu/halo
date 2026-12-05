"""Auto-accept operating points: thresholds set on calibration contracts, checked on test contracts.

Usage: python competition/ft_nemotron/op_point.py --categories <categories.json>
           --calib-gold <calib.jsonl> --calib-raw <raw.jsonl> --test-gold <test.jsonl> --test-raw <raw.jsonl> --out <json>
           [--calib-raw-windows <raw.jsonl> --test-raw-windows <raw.jsonl>]
Follows FarseenSh/contract-extraction's definition: a contract is auto-accepted when its confidence clears the
threshold; risk is the share of wrong cells among accepted contracts, a cell being right only with no miss and no extra
passage; the threshold is the lowest on calibration whose accepted set (at least 5 contracts) stays within the target.
The same is reported per clause type (a lawyer checks only the clause types left unaccepted; at least 20 accepted), which
gives nine calibration units per contract instead of one.
"""

import argparse
import json
import math

from confidence import contract_confidences, load_raw
from harness import extract, scoring

RISK_TARGETS = (0.02, 0.05, 0.10)
MIN_ACCEPTED_CONTRACTS = 5
MIN_ACCEPTED_CLAUSES = 20


def _cell_correct(cell):
    return cell["state"] != "invalid" and cell["fn"] == 0 and cell["fp"] == 0


def _merged(raw_rows, names):
    """{contract_id: prediction} with each contract's replies merged as the harness's assembler merges them."""
    by_contract = {}
    for row in raw_rows:
        parsed = extract.INVALID if row.get("error") is not None else extract.parse_output(row.get("text"), names)
        by_contract.setdefault(row["contract_id"], []).append((row["chunk"], parsed))
    return {
        cid: extract.merge_chunks([p for _, p in sorted(parts, key=lambda x: x[0])], names)
        for cid, parts in by_contract.items()
    }


def _cell_prediction(merged, name):
    return merged if merged in (scoring.MISSING, scoring.INVALID) else merged.get(name, scoring.MISSING)


def _units(gold_rows, merged, names):
    """Scored cells per contract."""
    return [
        {
            name: scoring.score_cell(
                g["gold"][name], _cell_prediction(merged.get(g["contract_id"], scoring.MISSING), name), g["text"]
            )
            for name in names
        }
        for g in gold_rows
    ]


def _readings_agree(gold_rows, whole, windows, names):
    """Per contract, {clause type: whether the whole-contract and window readings agree}: both absent, or each passage
    of one reading matches one of the other's under the harness's rule. Needs no gold label."""
    agree = []
    for g in gold_rows:
        a, b = whole.get(g["contract_id"], scoring.MISSING), windows.get(g["contract_id"], scoring.MISSING)
        cells = {}
        for name in names:
            pa, pb = _cell_prediction(a, name), _cell_prediction(b, name)
            if scoring.MISSING in (pa, pb) or scoring.INVALID in (pa, pb):
                cells[name] = False
                continue
            spans = [p for p in (pa or []) if p and p.strip()]
            cell = scoring.score_cell(spans, pb, g["text"])
            cells[name] = cell["fn"] == 0 and cell["fp"] == 0
        agree.append(cells)
    return agree


def _signals(gold_rows, raw_rows, units, agree, names):
    """Contract confidences under each candidate signal; None where a contract has no usable reply. The gated signal
    rejects a contract outright when it quotes text the contract does not hold or, given a window reading, when the
    two readings disagree: checks that need no gold label and no model probability."""
    reply_mean = {}
    for row in raw_rows:
        if row.get("error") is None and row.get("mean_logprob") is not None:
            prev = reply_mean.get(row["contract_id"], math.inf)
            reply_mean[row["contract_id"]] = min(prev, row["mean_logprob"])
    cells = contract_confidences(raw_rows, names)

    def decision(cid):
        found = cells.get(cid, {})
        if len(found) < len(names) or any(math.isnan(c["p_present"]) for c in found.values()):
            return None
        return min(max(c["p_present"], 1 - c["p_present"]) for c in found.values())

    def decision_and_quote(cid):
        found = cells.get(cid, {})
        if len(found) < len(names) or any(math.isnan(c["p_present"]) for c in found.values()):
            return None
        return min(
            max(c["p_present"], 1 - c["p_present"])
            * (math.exp(c["value_mean_logprob"]) if c["p_present"] >= 0.5 else 1)
            for c in found.values()
        )

    def gated(g, unit, passes):
        mean = reply_mean.get(g["contract_id"])
        if mean is None:
            return None
        verbatim = all(c["not_verbatim"] == 0 for c in unit.values())
        return mean if verbatim and passes else -math.inf

    signals = {
        "reply_mean_logprob": [reply_mean.get(g["contract_id"]) for g in gold_rows],
        "clause_decision": [decision(g["contract_id"]) for g in gold_rows],
        "clause_decision_x_quote": [decision_and_quote(g["contract_id"]) for g in gold_rows],
        "reply_mean_if_verbatim": [gated(g, u, True) for g, u in zip(gold_rows, units, strict=True)],
    }
    if agree is not None:
        signals["reply_mean_if_verbatim_and_agree"] = [
            gated(g, u, all(a.values())) for g, u, a in zip(gold_rows, units, agree, strict=True)
        ]
    return signals


def _clause_signals(gold_rows, raw_rows, units, agree, names):
    """Per (contract, clause type) confidences, in units order then names order; None where the reply gives none. The
    checked signal rejects a clause outright when a quote is not in the contract or, given a window reading, when the
    two readings disagree on it."""
    found = contract_confidences(raw_rows, names)
    signals = {"clause_decision": [], "clause_decision_x_quote": [], "clause_checked": []}
    for i, (g, unit) in enumerate(zip(gold_rows, units, strict=True)):
        for name in names:
            c = found.get(g["contract_id"], {}).get(name)
            if c is None or math.isnan(c["p_present"]):
                for values in signals.values():
                    values.append(None)
                continue
            decision = max(c["p_present"], 1 - c["p_present"])
            quote = decision * (math.exp(c["value_mean_logprob"]) if c["p_present"] >= 0.5 else 1)
            passes = unit[name]["not_verbatim"] == 0 and (agree is None or agree[i][name])
            signals["clause_decision"].append(decision)
            signals["clause_decision_x_quote"].append(quote)
            signals["clause_checked"].append(quote if passes else -math.inf)
    return signals


def _risk_coverage(units, confidences, threshold):
    accepted = [u for u, c in zip(units, confidences, strict=True) if c is not None and c >= threshold]
    cells = [cell for u in accepted for cell in u.values()]
    if not cells:
        return {"coverage": 0.0, "risk": math.nan, "accepted": 0}
    return {
        "coverage": len(accepted) / len(units),
        "risk": sum(not _cell_correct(c) for c in cells) / len(cells),
        "accepted": len(accepted),
    }


def _pick_threshold(units, confidences, target, min_accepted):
    best = None
    for t in sorted({c for c in confidences if c is not None and c > -math.inf}, reverse=True):
        rc = _risk_coverage(units, confidences, t)
        if rc["accepted"] >= min_accepted and rc["risk"] <= target:
            best = t
    return best


def _auroc(scores, positives):
    pairs = [(s, p) for s, p in zip(scores, positives, strict=True) if s is not None]
    pos = [s for s, p in pairs if p]
    neg = [s for s, p in pairs if not p]
    if not pos or not neg:
        return math.nan
    wins = sum((a > b) + 0.5 * (a == b) for a in pos for b in neg)
    return wins / (len(pos) * len(neg))


def _error_free(units):
    return [all(_cell_correct(c) for c in u.values()) for u in units]


def _operating_points(calib_units, calib_signals, test_units, test_signals, min_accepted):
    """{signal: AUROCs for an error-free unit and, per risk target, the calibration threshold and what it accepts}."""
    report = {}
    for signal, calib_conf in calib_signals.items():
        test_conf = test_signals[signal]
        row = {
            "calib_auroc_error_free": _auroc(calib_conf, _error_free(calib_units)),
            "test_auroc_error_free": _auroc(test_conf, _error_free(test_units)),
            "targets": [],
        }
        for target in RISK_TARGETS:
            t = _pick_threshold(calib_units, calib_conf, target, min_accepted)
            entry = {"target_risk": target, "threshold": t}
            if t is not None:
                entry["calibration"] = _risk_coverage(calib_units, calib_conf, t)
                entry["test"] = _risk_coverage(test_units, test_conf, t)
            row["targets"].append(entry)
        report[signal] = row
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--categories", required=True)
    parser.add_argument("--calib-gold", required=True)
    parser.add_argument("--calib-raw", required=True)
    parser.add_argument("--test-gold", required=True)
    parser.add_argument("--test-raw", required=True)
    parser.add_argument("--calib-raw-windows")
    parser.add_argument("--test-raw-windows")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    if (args.calib_raw_windows is None) != (args.test_raw_windows is None):
        parser.error("give the window replies for both calibration and test, or for neither")
    with open(args.categories, encoding="utf-8") as f:
        names = [c["name"] for c in json.load(f)]
    split = {}
    for name, gold_path, raw_path, windows_path in (
        ("calib", args.calib_gold, args.calib_raw, args.calib_raw_windows),
        ("test", args.test_gold, args.test_raw, args.test_raw_windows),
    ):
        gold = load_raw(gold_path)
        raw = load_raw(raw_path)
        whole = _merged(raw, names)
        units = _units(gold, whole, names)
        agree = (
            None
            if windows_path is None
            else _readings_agree(gold, whole, _merged(load_raw(windows_path), names), names)
        )
        split[name] = (
            units,
            _signals(gold, raw, units, agree, names),
            _clause_signals(gold, raw, units, agree, names),
        )

    clause_units = {k: [{n: u[n]} for u in units for n in names] for k, (units, _, _) in split.items()}
    report = {
        "per_contract": _operating_points(
            split["calib"][0], split["calib"][1], split["test"][0], split["test"][1], MIN_ACCEPTED_CONTRACTS
        ),
        "per_clause": _operating_points(
            clause_units["calib"], split["calib"][2], clause_units["test"], split["test"][2], MIN_ACCEPTED_CLAUSES
        ),
        "unfiltered_cell_error": {
            k: sum(not _cell_correct(c) for u in v[0] for c in u.values()) / (len(v[0]) * len(names))
            for k, v in split.items()
        },
    }
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    cell_error = report["unfiltered_cell_error"]
    print(f"unfiltered cell error: calibration {cell_error['calib']:.3f}, test {cell_error['test']:.3f}")
    for unit in ("per_contract", "per_clause"):
        for signal, row in report[unit].items():
            print(
                f"{unit} {signal}: AUROC (error-free) calibration {row['calib_auroc_error_free']:.3f}, "
                f"test {row['test_auroc_error_free']:.3f}"
            )
            for entry in row["targets"]:
                if entry["threshold"] is None:
                    print(f"   target {entry['target_risk']:.2f}: no threshold on calibration")
                else:
                    c, t = entry["calibration"], entry["test"]
                    print(
                        f"   target {entry['target_risk']:.2f}: calibration accepts {c['coverage']:.2f} at risk "
                        f"{c['risk']:.3f}; test accepts {t['coverage']:.2f} at risk {t['risk']:.3f}"
                    )


if __name__ == "__main__":
    main()
