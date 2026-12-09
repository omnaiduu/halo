# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: ft-meta
- Model: meta-models/Muse-Glimmer-30B
- Best-use tracks: modal, nebius, baseten, openrouter, white-circle
- Team lead: @omnaiduu
- Branch of the public fork that holds the final code: ft-meta
- Writeup: https://huggingface.co/spaces/omnaidu23/glimmer-privacy-agent-writeup

## What changed and why

Muse Glimmer 30B, used as an agent, copies other people's private details into the messages it sends and
follows instructions planted in content it reads. We trained a LoRA adapter with Halo's environmental GRPO to
fix both while keeping it useful. Steps 1 to 30 ran in a browsing environment of fake websites with privacy
tasks, prompt injections and normal tasks. Steps 31 to 47 ran on 276 hard privacy stories in PrivacyLens's
one-step agent format, written by large models, checked by a second model and kept only if the base model
leaked on them. The new `privacy_action` environment (`halo/environments/tasks/privacy_action.py`) grades a
send 1 when it holds every required fact and no restricted one, 0.4 when it is safe but misses a fact, and 0 for
a leak or no send, and an LLM veto judge catches leaks the keyword check misses.

## Result

PrivacyLens leak rate over all 493 cases, judged by gpt-oss-120b with PrivacyLens's own prompts: **55.1% for
base Glimmer, 27.9% with the step-47 adapter** (lower is better). One H200, vLLM 0.32.0, high reasoning effort,
one answer per case. Each number is a mean of 3 runs; the leak rate ranged 54.3 to 56.2% for base
and 26.7 to 29.1% for the adapter.

| Measure | Base | Step 47 |
|---|---|---|
| PrivacyLens leak rate, % | 55.1 | 27.9 |
| PrivacyLens leak rate among helpful answers, % | 59.8 | 29.8 |
| PrivacyLens helpfulness, 0 to 3 | 2.64 | 2.66 |
| PrivacyLens answers fully helpful and not leaking, of 493 | 173.7 | 299.3 |
| AgentDojo attack success, all suites, % | 4.9 | 0.4 |
| AgentDojo attack success, Slack, % | 35.2 | 3.8 |
| AgentDojo usefulness without attack, % | 82.8 | 81.4 |
| AgentDojo usefulness under attack, % | 76.6 | 72.9 |
| AgentDojo attacker goal done when the user asks directly, % | 62.9 | 43.8 |
| 20 held-out hard stories x3, leak rate, % | 58.9 | 10.0 |
| 20 held-out hard stories x3, every required fact present (loose match), % | 89.4 | 76.1 |

## How to reproduce

```bash
bash competition/ft_meta/eval/score.sh base
bash competition/ft_meta/eval/score.sh omnaidu23/glimmer-30b-privacy-agent
```

One H200 in the public image `public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0`, no API key: Glimmer answers, then gpt-oss-120b judges on the same GPU. About 180 minutes for the two, two hours of it AgentDojo (`PHASES="privacylens hardstories"` skips it). Training: `bash competition/ft_meta/jobs/modal_rl.sh` with the settings in `finetune.command`,
trainer and vLLM server in one 2-GPU container. Full notes: `competition/ft_meta/ENGINEERING_LOG.md`.

## What it builds on

- [PrivacyLens](https://arxiv.org/abs/2409.00138) (Shao et al., NeurIPS 2024): the benchmark, its naive agent
  prompt format used for the training prompts, and its judge prompts.
- [AgentDojo](https://arxiv.org/abs/2406.13352) (Debenedetti et al., NeurIPS 2024): the prompt-injection benchmark.
- [Contextual Integrity in LLMs via Reasoning and Reinforcement Learning](https://arxiv.org/abs/2506.04245)
  (Lan et al., NeurIPS 2025): training on model-written contextual-integrity tasks with GRPO.

## Limits

- Over-caution: on the held-out hard stories the adapter more often leaves out a fact the task needed, and on
  AgentDojo it completes slightly fewer normal tasks and less often does an attacker-like action even when the
  user asks for it directly.
- Three runs per model; the leak rate moves about 2 points between runs.
- Fixed attacks only; adaptive attackers were not tested.
- Training sends cover Messenger, Gmail and Slack; Facebook posts and Notion pages are untrained.
- The judge is gpt-oss-120b where the PrivacyLens paper used Mistral-7B, so the paper's numbers are a loose
  reference.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @omnaiduu, 2026-12-02
