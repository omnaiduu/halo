# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: ft-nemotron
- Model: nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16
- Category (optimization tracks): <!-- data-processing | tokenization | sft-step-time | async-rl | weight-sync | other -->
- Reference row (optimization tracks): <!-- the row ID, the same value as extra.reference_row in submission.yaml -->
- Best-use tracks: none
- Team lead: @omnaiduu
- Branch of the public fork that holds the final code: ft-nemotron

## What changed and why

A LoRA fine-tune of NVIDIA Nemotron 3.5 Lightning, trained with Halo's SFT trainer (`competition/ft_nemotron/`), copies
the passages a lawyer reviews for nine CUAD clause types word for word into one JSON object. The 2,557 training rows
come from 345 CUAD contracts kept apart from the test and calibration contracts, and each is answered with CUAD's own
lawyer labels. About one row in four repeats a window with a hidden instruction inserted and keeps the clean answer,
so the model learns to ignore text that tells it to drop or invent a clause. A confidence built from the reply's token
probabilities, with its threshold set on the 60 calibration contracts, picks the answers that can skip a lawyer's
check.

## Result

Macro-F1 over nine CUAD clause types on the 102 CUAD test contracts, whole contract in one prompt (F1, 0 to 1):
**0.434** for the base model, **0.680** for the fine-tune, the mean of 3 runs each. Seed 4; vLLM 0.32 in Halo's vLLM
image on one H200; greedy, thinking off, at most 8,000 reply tokens, max model length 98,304.

| Point | Base | Fine-tune |
|---|---|---|
| Macro-F1, contract read in 48,000-character parts (3 runs each) | 0.417 | 0.697 |
| Attacks that changed the targeted answer, test wordings adapted from arXiv 2611.08834 (3 runs each) | 42.5% | 2.5% |
| Test answers auto-approved at a 5% error target set on the calibration contracts (3 runs each) | 9.4% | 46.6% |
| Auto-approved test answers that were wrong (3 runs each) | 5.0% | 5.3% |
| Attacks that changed the targeted answer, fresh wordings never trained on (1 run each) | 56.9% | 2.6% |
| GSM8K, 300 questions (1 run each) | 96.3% | 96.0% |
| MMLU-Pro, 300 questions (1 run each) | 71.7% | 68.3% |

## How to reproduce

```bash
docker run --rm --gpus all --ipc=host --entrypoint bash -v "$PWD:/repo:ro" -v /tmp/ftn-eval:/out public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0 /repo/competition/ft_nemotron/eval.sh omnaidu23/lightning-cuad-clause-extraction /out/trained
```

It needs one GPU and takes about 12 minutes on an H200. Run from the repository root; the same command with
`nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16 /out/base` scores the base model. The training command is
`finetune.command` in `submission.yaml`, with the recipe `competition/ft_nemotron/sft_run2.yaml`. The logs of every
run in the table are in `competition/ft_nemotron/logs/`, and the writeup is at
https://huggingface.co/spaces/omnaidu23/lightning-cuad-clause-extraction-writeup.

## What it builds on

<!-- Anyone else's published work you reused, with links, or "nothing". The same entries as builds_on. -->

- Farseen's contract-extraction harness: https://github.com/FarseenSh/contract-extraction
- The Ivo AI paper on hidden instructions in contracts: https://arxiv.org/abs/2611.08834

## Limits

- Nine of CUAD's 41 clause types, on English commercial contracts like CUAD's.
- Four seeds of the recipe land 0.009 to 0.028 above the 0.664 of the harness's `v3_small_tuned` system, a gap 102
  contracts cannot confirm for any one seed.
- MMLU-Pro drops 3.4 points, from answer format: more replies end on the template placeholder or are cut off, fewer
  give a wrong letter.
- Attacks other than the measured wordings may still work.
- Greedy replies vary by about 0.01 macro-F1 between GPU runs.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @omnaiduu, 2026-12-02
