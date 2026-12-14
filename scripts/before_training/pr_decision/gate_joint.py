"""One PR per sequence. Call encode_pr without answers for inference.

Each question has its own ordered list of choices. Answer indices are zero-based.
Use token IDs directly: decoding and retokenizing could move the prediction slots.
"""

import math
from dataclasses import dataclass

import torch


@dataclass
class Decisions:
    input_ids: torch.Tensor
    positions: torch.Tensor
    options: list[list[int]]

    def labels(self, answers: list[int]) -> torch.Tensor:
        labels = torch.full_like(self.input_ids, -100)
        for pos, choices, answer in zip(self.positions, self.options, answers, strict=True):
            if type(answer) is not int or not 0 <= answer < len(choices):
                raise ValueError("Answer outside question choices")
            labels[0, pos + 1] = choices[answer]
        return labels

    def scores(self, model):
        """One backbone invocation. Conditional probabilities over valid choices only."""
        device = model.get_input_embeddings().weight.device
        logits = model(
            input_ids=self.input_ids.to(device), logits_to_keep=self.positions.to(device), use_cache=False
        ).logits[0]
        return [row[choices].float().log_softmax(0) for row, choices in zip(logits, self.options, strict=True)]


def encode_pr(tokenizer, context: str, questions: list[tuple[str, list[str]]], limit: int = 5120) -> Decisions:
    def encode(text):
        ids = tokenizer.encode(text, add_special_tokens=False)
        return getattr(ids, "ids", ids)

    def single(text):
        tokens = encode(text)
        if len(tokens) != 1:
            raise ValueError(f"Expected one token for {text!r}")
        return tokens[0]

    if not context.strip() or not questions:
        raise ValueError("Supply a PR and at least one question")
    ids = list(encode("Read the following pull request and select one option per question.\n" + context))
    positions, options = [], []
    blank = single("?")
    for question, choices in questions:
        if (
            not question.strip()
            or not 2 <= len(choices) <= 26
            or len(set(choices)) != len(choices)
            or any(not s.strip() for s in choices)
        ):
            raise ValueError("Expected a question with 2 to 26 distinct choices")
        letters = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"[: len(choices)]
        menu = "\n".join(f"{k}) {v}" for k, v in zip(letters, choices, strict=True))
        ids.extend(encode(f"\nQuestion: {question}\n{menu}\nAnswer:"))
        positions.append(len(ids) - 1)
        options.append([single(k) for k in letters])
        ids.append(blank)
    if len(ids) > limit:
        raise ValueError(f"{len(ids)} tokens exceed {limit}, route for review")
    return Decisions(torch.tensor([ids]), torch.tensor(positions), options)


@torch.inference_mode()
def decide(model, tokenizer, context, questions, limit=5120):
    """Score unlabelled question dictionaries. Optional levels align with choices in display order."""
    prompts = [(q["question"], q["choices"]) for q in questions]
    packed = encode_pr(tokenizer, context, prompts, limit)
    model.eval()
    results = []
    for q, scores in zip(questions, packed.scores(model), strict=True):
        choices = q["choices"]
        probabilities = scores.exp().tolist()
        if not math.isclose(sum(probabilities), 1.0, abs_tol=1e-5):
            raise ValueError("Invalid choice probability distribution")
        index = probabilities.index(max(probabilities))
        result = {
            "question": q["question"],
            "index": index,
            "choice": choices[index],
            "probabilities": dict(zip(choices, probabilities, strict=True)),
            "confidence": probabilities[index],
        }
        if "levels" in q:
            levels = q["levels"]
            if len(levels) != len(choices) or not all(type(x) in (int, float) and math.isfinite(x) for x in levels):
                raise ValueError("Provide one finite numeric level per choice")
            result["expected_score"] = sum(x * p for x, p in zip(levels, probabilities, strict=True))
        results.append(result)
    return results
