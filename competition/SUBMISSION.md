# PR System One

## Track

Team lead @omnaiduu · ft-gpt-oss · openai/gpt-oss-20b · public branch `pr-one`

## What changed and why

Review teams ask several questions about the same pull request. We encode its title, changed paths and edit counts once, then give each question a blank answer slot. Halo trains an attention LoRA adapter with loss only at those positions. The existing language model head scores the valid options together without generating an answer sequence.

## Result

- Judgments averaged 42.9398% for the base and 72.9552% with the adapter.
- File controls averaged 51.4146% for the base and 73.4825% with the adapter.
- Unfamiliar policies averaged 51.1728% for the base and 86.6358% with the adapter.

Each row averages three paired permutations on the same 216 PRs. See the manifest for each seed and the results folder for task-level reports.

## How to reproduce

Use Halo 1.3.1 on one H100, batch size one, BF16, 5,120-token cap. The evaluation uses seeds 42, 43 and 44. Allow for model download in addition to the measured run.

```bash
python scripts/before_training/pr_decision/gate_final.py --side both
```

To retrain, run `bash scripts/before_training/pr_decision/train_release.sh` in the same environment. It reconstructs the recorded recipe in a fresh output directory.

## What it builds on

[Halo](https://github.com/whitecircle/halo), [GPT-OSS](https://huggingface.co/openai/gpt-oss-20b), [Unsloth BF16](https://huggingface.co/unsloth/gpt-oss-20b-BF16), [Kimi labels](https://huggingface.co/moonshotai/Kimi-K3.1-Pro) and [source PRs](https://huggingface.co/datasets/omnaidu23/halo-pr-one-data/blob/main/provenance.csv). Clef and Jev inspired the interface.

## Limits

Teacher agreement uses unverified Kimi judgments. The student sees only metadata. Unseen file policies reuse the evaluation PRs. Latency compares uncached serial scoring with joint scoring, with no text generation. Keep merge decisions under human review.

## Acknowledgment

- Rules read and accepted by: @omnaiduu, 2026-12-11
