# PR System One

Use a clean checkout of branch `pr-one` inside the Halo 1.3.1 Hopper image. Run from the repository root on one H100. The evaluator downloads public artifacts and writes outside the checkout.

```bash
python scripts/before_training/pr_decision/gate_final.py --side both
```

Use `--side base` or `--side adapter` to score one model. The default seeds 42, 43 and 44 permute questions and option order in lockstep across systems. The headline is the arithmetic mean of `per_source.kimi.accuracy`. The other sources and the five unseen file policies have separate metrics. Evaluate a locally trained adapter by passing its checkpoint directory via `--adapter`. The GPU diagnostic times one joint call against ten sequential uncached calls on the same adapter. It includes tokenization and synchronization, discards two warmups and alternates the order over 16 development PRs.

## Training

```bash
bash scripts/before_training/pr_decision/train_release.sh
```

The script places a fresh run under `/tmp/pr-one-run` by default. Set RUN_DIR to an unused absolute path on a persistent volume. The last adapter is at `pilot/adapter/checkpoint-50`. The training tokenizer is the original GPT-OSS tokenizer, checked by hash. The evaluation tokenizer is bundled with the pinned BF16 model. The same seeds never turn the evaluation into independent data.

## Data provenance

The [dataset](https://huggingface.co/datasets/omnaidu23/halo-pr-one-data) includes the exact rows used, PR references, merge commit IDs and labels. The published data is sufficient to retrain without collecting PRs or paying for teacher calls. The collection scripts document the earlier research pipeline. Rerunning collection on changing repositories or regenerating labels with an external service will not reproduce the frozen judgments byte for byte.

1. The outcome and typed-question scripts extract merge metadata and per-file line counts. The Kimi scripts ask a teacher for behavior, component, caller impact and review effort. Teacher prompts used richer PR evidence than the student receives. The labeler requires separate API access and incurs costs. It is never called by the release training or scoring scripts.
2. `gate_joint_data.py` filters incomplete examples, splits repositories, removes repeated diff text, creates paired controls and assigns a development partition. `gate_balanced.py` selects 400 unique training PRs and varies policy polarity. Earlier risk questions are excluded.
3. `gate_release.py SOURCE OUTPUT` projects the selected train, dev and eval JSONL files onto metadata only and creates novel.jsonl with `gate_novel.py`. The original code changes and descriptions are omitted. `competition/results` records the final data fingerprints.
4. The model emits a distribution over the answer letters at designated positions. No correct answers are included in its input. A later question can attend to earlier questions and placeholders. Reviewers should inspect the patch before making a merge decision.

The historical labeler was adapted for direct use with a user-supplied BASETEN_API_KEY. A fallback is active only if NEBIUS_TOKEN_FACTORY_KEY is supplied. Neither credential is used to reproduce the release training or evaluation.
