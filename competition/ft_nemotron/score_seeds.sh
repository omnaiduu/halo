#!/usr/bin/env bash
# Score trained seeds, beside a reference system's predictions when given: macro-F1 on the test contracts (whole and
# 48k-character windows), the hidden-instruction test and the auto-accept operating points, with the window reading when
# a seed's replies include calib_w48k.jsonl. Prints each seed and the mean and spread across seeds.
# Usage: bash competition/ft_nemotron/score_seeds.sh <data dir> <attacks.jsonl> <reference preds.jsonl | -> <out dir>
#            <label>=<raw reply dir> ...
# <data dir> holds categories.json, test.jsonl and calib.jsonl; each raw reply dir holds the scoring job's replies.
# With - for the reference, the paired comparisons are against the first label's whole-contract reading.
set -euo pipefail

here=$(cd "$(dirname "$0")" && pwd)
data=$1 attacks=$2 reference=$3 out=$4
shift 4
C=$data/categories.json P=$out/preds E=$out/scores
mkdir -p "$P" "$E"
cd "$here"
preds=()
[ "$reference" = - ] || preds+=("$reference")
for pair in "$@"; do
  label=${pair%%=*} dir=${pair#*=}
  for split in test_whole test_w48k calib_whole attack_whole; do
    python3 -IB harness/assemble.py "$C" "$dir/$split.jsonl" "$P/${label}_${split#*_}__${split%%_*}.jsonl" | tail -n 1
  done
  preds+=("$P/${label}_whole__test.jsonl" "$P/${label}_w48k__test.jsonl")
done
python3 -IB harness/evaluate.py --gold "$data/test.jsonl" --out "$E/test.json" "${preds[@]}" > "$E/test.txt"
for pair in "$@"; do
  label=${pair%%=*} dir=${pair#*=}
  python3 attack_eval.py --attacks "$attacks" --clean-gold "$data/test.jsonl" \
    --clean-preds "$P/${label}_whole__test.jsonl" --attack-preds "$P/${label}_whole__attack.jsonl" \
    --out "$E/attack_$label.json" > "$E/attack_$label.txt"
  windows=()
  if [ -f "$dir/calib_w48k.jsonl" ]; then
    windows=(--calib-raw-windows "$dir/calib_w48k.jsonl" --test-raw-windows "$dir/test_w48k.jsonl")
  fi
  python3 op_point.py --categories "$C" --calib-gold "$data/calib.jsonl" --calib-raw "$dir/calib_whole.jsonl" \
    --test-gold "$data/test.jsonl" --test-raw "$dir/test_whole.jsonl" "${windows[@]}" --out "$E/op_$label.json" \
    > "$E/op_$label.txt"
done
python3 - "$E/test.json" "$(basename "$reference" .jsonl)" "$@" <<'PY'
import json
import statistics
import sys

report, reference, labels = sys.argv[1], sys.argv[2], [p.split("=", 1)[0] for p in sys.argv[3:]]
with open(report) as f:
    r = json.load(f)
f1 = {k: v["macro"]["f1"] for k, v in r["systems"].items()}
if reference == "-":
    reference = f"{labels[0]}_whole__test"
else:
    print(f"reference {reference}: {f1[reference]:.3f}")
for win in ("whole", "w48k"):
    vals = [f1[f"{label}_{win}__test"] for label in labels]
    spread = f", sd {statistics.stdev(vals):.3f}" if len(vals) > 1 else ""
    print(f"{win}: " + ", ".join(f"{label} {v:.3f}" for label, v in zip(labels, vals)) +
          f" | mean {statistics.mean(vals):.3f}{spread}")
for row in r["paired_vs_reference"]:
    lo, hi = row["ci95"]
    print(f"  {row['system']} vs {reference}: {row['diff']:+.3f} [{lo:+.3f}, {hi:+.3f}] p={row['p']:.3f}")
PY
