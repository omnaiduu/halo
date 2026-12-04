"""Auto-accept operating points: thresholds set on calibration contracts, checked on test contracts.

Usage: python competition/ft_nemotron/op_point.py --categories <categories.json>
           --calib-gold <calib.jsonl> --calib-raw <raw.jsonl> --test-gold <test.jsonl> --test-raw <raw.jsonl> --out <json>
Follows FarseenSh/contract-extraction's definition: a contract is auto-accepted when its confidence clears the
threshold; risk is the share of wrong cells among accepted contracts, a cell being right only with no miss and no extra
passage; the threshold is the lowest on calibration whose accepted set (at least 5 contracts) stays within the target.
"""

import argparse
import json
import math

from confidence import contract_confidences, load_raw
from harness import extract, scoring

RISK_TARGETS = (0.02, 0.05, 0.10)


def _cell_correct(cell):
    return cell["state"] != "invalid" and cell["fn"] == 0 and cell["fp"] == 0


def _units(gold_rows, raw_rows, names):
    """Scored cells per contract, from raw replies merged as the harness's assembler merges them."""
    by_contract = {}
    for row in raw_rows:
        parsed = extract.INVALID if row.get("error") is not None else extract.parse_output(row.get("text"), names)
        by_contract.setdefault(row["contract_id"], []).append((row["chunk"], parsed))
    units = []
    for g in gold_rows:
        parts = [p for _, p in sorted(by_contract.get(g["contract_id"], []), key=lambda x: x[0])]
        merged = extract.merge_chunks(parts, names) if parts else scoring.MISSING
        unit = {}
        for name in names:
            pred = merged if merged in (scoring.MISSING, scoring.INVALID) else merged.get(name, scoring.MISSING)
            unit[name] = scoring.score_cell(g["gold"][name], pred, g["text"])
        units.append(unit)
    return units


def _signals(gold_rows, raw_rows, names):
    """Contract confidences under each candidate signal; None where a contract has no usable reply."""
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

    return {
        "reply_mean_logprob": [reply_mean.get(g["contract_id"]) for g in gold_rows],
        "clause_decision": [decision(g["contract_id"]) for g in gold_rows],
        "clause_decision_x_quote": [decision_and_quote(g["contract_id"]) for g in gold_rows],
    }


def _risk_coverage(units, confidences, threshold):
    accepted = [u for u, c in zip(units, confidences, strict=True) if c is not None and c >= threshold]
    cells = [cell for u in accepted for cell in u.values()]
    if not cells:
        return {"coverage": 0.0, "risk": math.nan, "contracts": 0}
    return {
        "coverage": len(accepted) / len(units),
        "risk": sum(not _cell_correct(c) for c in cells) / len(cells),
        "contracts": len(accepted),
    }


def _pick_threshold(units, confidences, target):
    best = None
    for t in sorted({c for c in confidences if c is not None}, reverse=True):
        rc = _risk_coverage(units, confidences, t)
        if rc["contracts"] >= 5 and rc["risk"] <= target:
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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--categories", required=True)
    parser.add_argument("--calib-gold", required=True)
    parser.add_argument("--calib-raw", required=True)
    parser.add_argument("--test-gold", required=True)
    parser.add_argument("--test-raw", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    with open(args.categories, encoding="utf-8") as f:
        names = [c["name"] for c in json.load(f)]
    split = {}
    for name, gold_path, raw_path in (
        ("calib", args.calib_gold, args.calib_raw),
        ("test", args.test_gold, args.test_raw),
    ):
        gold = load_raw(gold_path)
        raw = load_raw(raw_path)
        split[name] = (_units(gold, raw, names), _signals(gold, raw, names))

    report = {}
    for signal in split["calib"][1]:
        calib_units, calib_conf = split["calib"][0], split["calib"][1][signal]
        test_units, test_conf = split["test"][0], split["test"][1][signal]
        error_free = [all(_cell_correct(c) for c in u.values()) for u in test_units]
        row = {"test_auroc_error_free_contract": _auroc(test_conf, error_free), "targets": []}
        for target in RISK_TARGETS:
            t = _pick_threshold(calib_units, calib_conf, target)
            entry = {"target_risk": target, "threshold": t}
            if t is not None:
                entry["calibration"] = _risk_coverage(calib_units, calib_conf, t)
                entry["test"] = _risk_coverage(test_units, test_conf, t)
            row["targets"].append(entry)
        report[signal] = row
    cell_error = {
        k: sum(not _cell_correct(c) for u in v[0] for c in u.values()) / (len(v[0]) * len(names))
        for k, v in split.items()
    }
    report["unfiltered_cell_error"] = cell_error
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print(f"unfiltered cell error: calibration {cell_error['calib']:.3f}, test {cell_error['test']:.3f}")
    for signal, row in report.items():
        if signal == "unfiltered_cell_error":
            continue
        print(f"{signal}: test AUROC (error-free contract) {row['test_auroc_error_free_contract']:.3f}")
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
