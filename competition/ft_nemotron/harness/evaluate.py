"""Evaluate prediction files against a gold split, with contract-bootstrap CIs.

Usage:
    python3 -I src/evaluate.py --gold data/pilot/test.jsonl --out results/eval.json \
        results/preds/A.jsonl results/preds/B.jsonl ...

Prediction file: one JSON object per contract,
    {"contract_id": ..., "predictions": {category: [spans] | null}}   (null = clause absent)
or  {"contract_id": ..., "predictions": "INVALID"}                    (unparseable output).
A category key left out counts as MISSING; a contract left out counts as MISSING everywhere.
The first prediction file is the reference for paired comparisons (Holm-corrected).
"""
import argparse
import collections
import glob
import hashlib
import json
import math
import os
import platform
import random
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import scoring  # noqa: E402
import stats  # noqa: E402

HEADLINE = ["f1", "f2", "precision", "recall", "no_answer_fpr", "false_null_rate", "invalid_rate"]


def load_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def sha256(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def score_system(gold_rows, pred_path, categories):
    preds = {r["contract_id"]: r["predictions"] for r in load_jsonl(pred_path)}
    absent = [g["contract_id"] for g in gold_rows if g["contract_id"] not in preds]
    units = []
    for g in gold_rows:
        p = preds.get(g["contract_id"], scoring.MISSING)
        unit = {}
        for cat in categories:
            if p in (scoring.MISSING, scoring.INVALID):
                pred = p
            else:
                pred = p.get(cat, scoring.MISSING)
            unit[cat] = scoring.score_cell(g["gold"][cat], pred, g["text"])
        units.append(unit)
    return units, absent


def per_category(units, categories):
    return {cat: scoring.category_metrics([u[cat] for u in units]) for cat in categories}


def bootstrap_macros(units, categories, b, seed):
    rng = random.Random(seed)
    n = len(units)
    samples = {k: [] for k in HEADLINE}
    for _ in range(b):
        pc = per_category([units[rng.randrange(n)] for _ in range(n)], categories)
        for k in HEADLINE:
            v = scoring.macro(pc, k)
            if not math.isnan(v):
                samples[k].append(v)
    return {k: (stats._percentile(sorted(v), 0.025), stats._percentile(sorted(v), 0.975))
            for k, v in samples.items()}


def fmt(x):
    return "  n/a" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.3f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gold", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--b", type=int, default=stats.B_DEFAULT)
    ap.add_argument("--seed", type=int, default=stats.SEED_DEFAULT)
    ap.add_argument("preds", nargs="+")
    args = ap.parse_args()

    gold_rows = load_jsonl(args.gold)
    categories = list(gold_rows[0]["gold"])
    report = {"lineage": {
        "gold": {"path": args.gold, "sha256": sha256(args.gold)},
        "code": {os.path.basename(p): sha256(p)
                 for p in sorted(glob.glob(os.path.join(os.path.dirname(os.path.abspath(__file__)), "*.py")))},
        "bootstrap": {"b": args.b, "seed": args.seed, "unit": "contract"},
        "python": platform.python_version(),
        "run_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }, "systems": {}}

    scored = {}
    for path in args.preds:
        name = os.path.splitext(os.path.basename(path))[0]
        units, absent = score_system(gold_rows, path, categories)
        scored[name] = units
        pc = per_category(units, categories)
        codes = collections.Counter(code for u in units for cell in u.values() for code in cell["codes"])
        report["systems"][name] = {
            "predictions": {"path": path, "sha256": sha256(path), "contracts_missing": len(absent)},
            "macro": {k: scoring.macro(pc, k) for k in HEADLINE},
            "macro_ci95": bootstrap_macros(units, categories, args.b, args.seed),
            "per_category": pc,
            "failure_codes": dict(sorted(codes.items())),
        }

    names = list(scored)
    ref = names[0]
    comparisons = []
    f1 = lambda units: scoring.macro(per_category(units, categories), "f1")  # noqa: E731
    for name in names[1:]:
        d, lo, hi, p = stats.paired_bootstrap(scored[name], scored[ref], f1, args.b, args.seed)
        comparisons.append({"system": name, "vs": ref, "metric": "macro_f1", "diff": d, "ci95": [lo, hi], "p": p})
    for c, adj in zip(comparisons, stats.holm([c["p"] for c in comparisons])):
        c["p_holm"] = adj
    report["paired_vs_reference"] = comparisons

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    n = len(gold_rows)
    print(f"gold: {args.gold}  ({n} contracts, {len(categories)} categories, contract bootstrap B={args.b})\n")
    print(f"{'system':12s} {'macro-F1 [95% CI]':24s} {'F2':>6s} {'P':>6s} {'R':>6s} {'noAnsFPR':>9s} {'falseNull':>9s} {'invalid':>8s}")
    for name, s in report["systems"].items():
        m, ci = s["macro"], s["macro_ci95"]["f1"]
        print(f"{name:12s} {fmt(m['f1'])} [{fmt(ci[0])}, {fmt(ci[1])}]   {fmt(m['f2']):>6s} {fmt(m['precision']):>6s}"
              f" {fmt(m['recall']):>6s} {fmt(m['no_answer_fpr']):>9s} {fmt(m['false_null_rate']):>9s} {fmt(m['invalid_rate']):>8s}")
    print()
    for name, s in report["systems"].items():
        print(f"[{name}] failure codes: {s['failure_codes'] or 'none'}")
        for cat, m in s["per_category"].items():
            print(f"   {cat:24s} pos/neg {m['support_pos']:3d}/{m['support_neg']:3d}  F1 {fmt(m['f1'])}"
                  f"  noAnsFPR {fmt(m['no_answer_fpr'])}  falseNull {fmt(m['false_null_rate'])}"
                  f"  bestJ {fmt(m['mean_best_jaccard'])}")
    print()
    for c in comparisons:
        print(f"{c['system']} - {c['vs']}: macro-F1 diff {c['diff']:+.3f} [{fmt(c['ci95'][0])}, {fmt(c['ci95'][1])}]"
              f"  p={c['p']:.4f}  Holm p={c['p_holm']:.4f}")
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
