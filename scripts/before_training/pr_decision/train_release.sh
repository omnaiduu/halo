#!/bin/bash
# Run from the repo root in the Halo 1.3.1 Hopper image, using a new output directory.
set -euo pipefail
D=scripts/before_training/pr_decision
export PYTHONPATH="$PWD" PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export RUN_DIR="${RUN_DIR:-/tmp/pr-one-run}"
python - <<'PY'
import os
from pathlib import Path
from huggingface_hub import snapshot_download
root = Path(os.environ["RUN_DIR"])
root.mkdir(exist_ok=False, parents=True)
snapshot_download("omnaidu23/halo-pr-one-data",repo_type="dataset",allow_patterns=["train.jsonl","dev.jsonl"],local_dir=root/"input")
snapshot_download("openai/gpt-oss-20b",allow_patterns=["tokenizer.json"],local_dir=root/"input")
PY
(cd "$RUN_DIR/input" && echo "0614fe83cadab421296e664e1f48f4261fa8fef6e03e63bb75c20f38e37d07d3  tokenizer.json" | sha256sum -c -)
python "$D/gate_joint_train.py" "$RUN_DIR/input/train.jsonl" "$RUN_DIR/input/dev.jsonl" "$RUN_DIR/pilot" --tokenizer "$RUN_DIR/input/tokenizer.json"
python - <<'PY'
import os
from pathlib import Path
import yaml
from huggingface_hub import snapshot_download
root = Path(os.environ["RUN_DIR"]).resolve()/"pilot"
cfg = yaml.safe_load(Path("examples/sft/gptoss/pr-one.yaml").read_text())
cfg.update(dataset=str(root/"dataset"),output_dir=str(root/"adapter"))
(root/"train.yaml").write_text(yaml.safe_dump(cfg))
snapshot_download("unsloth/gpt-oss-20b-BF16",revision="5a6fe4c0c1a86147cb9dc1bb99486e61d12a3c9e")
PY
python scripts/training/sft.py "$RUN_DIR/pilot/train.yaml"
